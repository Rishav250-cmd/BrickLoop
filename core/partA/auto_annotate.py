"""High-precision auto-annotation of the video frames.

Per video, frames in time order:
  1. YOLO11m-seg detections (conf>=0.25) + colour/shape rule correction of classes
  2. dark-blob proposals for black parts the detector misses (only inside the box area)
  3. IoU tracking across frames -> per-track class vote, gap filling, removal of flicker FPs
  4. stacked L-beam fix (beam_1x5 touching an L_beam_3x5 = hidden second L-beam)
  5. SAM2 (box-prompted) mask refinement; YOLO mask kept when SAM disagrees (IoU<0.6)
Human-labelled frames (ezyZip-4) are copied as-is.
"""
import argparse, csv, glob, os, re, shutil, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import feats, rule_class
from dark_proposals import dark_proposals, yellow_proposals, stacked_L_fix, isolated_pins, pin_length_class
from predict import draw, NAMES
from ultralytics import YOLO, SAM

ROOT = r'D:/Downloads/Computer vision 2.0'


def bbox(p):
    x, y, w, h = cv2.boundingRect(p.astype(np.int32))
    return np.array([x, y, x + w, y + h], float)


def iou_box(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def mask_of(p, shape):
    m = np.zeros(shape[:2], np.uint8); cv2.fillPoly(m, [p.astype(np.int32)], 1); return m > 0


def detect(model, files, conf):
    """Stage 1+2: per-frame detections."""
    out = []
    for i in range(0, len(files), 16):
        batch = files[i:i + 16]
        for f, r in zip(batch, model.predict(batch, imgsz=1280, conf=conf, retina_masks=True, verbose=False)):
            img = r.orig_img
            dets = []
            if r.masks is not None:
                for xy, c, s in zip(r.masks.xy, r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                    if len(xy) < 3:
                        continue
                    p = cv2.approxPolyDP(xy.astype(np.float32).reshape(-1, 1, 2), 1.5, True).reshape(-1, 2).astype(np.int32)
                    if len(p) < 3:
                        continue
                    rc = rule_class(feats(img, p), int(c), float(s))
                    if rc == -2 or (rc < 0 and s < 0.5):
                        continue
                    dets.append(dict(p=p, c=rc if rc >= 0 else int(c), s=float(s)))
            # dark proposals, restricted to the region spanned by the detected parts
            if dets:
                hull = cv2.convexHull(np.vstack([d['p'] for d in dets]))
                region = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(region, [hull], 1)
                region = cv2.dilate(region, np.ones((121, 121), np.uint8))
                yel = np.zeros(img.shape[:2], np.uint8)
                for d in dets:
                    if d['c'] in (5, 6, 7):
                        cv2.fillPoly(yel, [d['p']], 1)
                for p in dark_proposals(img, [d['p'] for d in dets]):
                    mp = mask_of(p, img.shape)
                    if region[mp].mean() < 0.9:
                        continue
                    ring = cv2.dilate(mp.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
                    ring &= ~mp
                    if yel[ring].mean() > 0.15:
                        continue                            # shadow under a yellow beam
                    rc = rule_class(feats(img, p))
                    a_ = cv2.contourArea(p)
                    if rc in (0, 3, -1) and a_ < 3200:
                        rc = 3 if a_ > 1900 else 0          # pin length from area (2L ~1600 px, 3L ~2200 px)
                    if rc in (0, 3):
                        dets.append(dict(p=p.astype(np.int32), c=rc, s=0.5, prop=True))
                for p in yellow_proposals(img, [d['p'] for d in dets]):
                    if region[mask_of(p, img.shape)].mean() < 0.9:
                        continue
                    f_ = feats(img, p)
                    rc = 5 if (f_['solid'] < 0.85 and f_['area'] > 4000) else rule_class(f_)
                    if rc in (5, 6, 7):
                        dets.append(dict(p=p.astype(np.int32), c=rc, s=0.5, prop=True))
            H, W = img.shape[:2]
            EXP = [1600, 1800, 2600, 2280, 5470, 8700, 8285, 6476]
            for d in dets:
                d['b'] = bbox(d['p'])
            dets = [d for d in dets if not ((d['b'][0] <= 3 or d['b'][1] <= 3 or d['b'][2] >= W - 3 or d['b'][3] >= H - 3)
                                            and cv2.contourArea(d['p']) < 0.6 * EXP[d['c']])]
            out.append(dets)
        print(f'  detect {min(i + 16, len(files))}/{len(files)}', flush=True)
    return out


def temporal(frames, max_gap=6, iou_th=0.3):
    """Stage 3: greedy IoU tracking, class vote, gap filling, flicker removal."""
    tracks = []  # each: dict(dets={t: det}, last=t)
    for t, dets in enumerate(frames):
        active = [k for k, tr in enumerate(tracks) if t - tr['last'] <= max_gap]
        pairs = sorted(((iou_box(d['b'], tracks[k]['dets'][tracks[k]['last']]['b']), i, k)
                        for i, d in enumerate(dets) for k in active), reverse=True)
        used_d, used_t = set(), set()
        for v, i, k in pairs:
            if v < iou_th or i in used_d or k in used_t:
                continue
            tracks[k]['dets'][t] = dets[i]; tracks[k]['last'] = t; used_d.add(i); used_t.add(k)
        for i, d in enumerate(dets):
            if i not in used_d:
                tracks.append(dict(dets={t: d}, last=t))
    new = [[] for _ in frames]
    stats = dict(tracks=0, dropped=0, relabelled=0, filled=0)
    for tr in tracks:
        ts = sorted(tr['dets'])
        ds = [tr['dets'][t] for t in ts]
        mean_s = np.mean([d['s'] for d in ds])
        if len(ts) < 3 and mean_s < 0.7:
            stats['dropped'] += 1; continue
        if len(ts) < 10 and all(d.get('prop') for d in ds) and len(frames) > 50:
            stats['dropped'] += 1; continue     # proposal-only short tracks are unreliable
        stats['tracks'] += 1
        votes = np.zeros(8)
        for d in ds:
            votes[d['c']] += max(d['s'], 0.3)
        c = int(votes.argmax())
        for t, d in zip(ts, ds):
            if d['c'] != c:
                stats['relabelled'] += 1
            new[t].append(dict(d, c=c))
        for a, b in zip(ts[:-1], ts[1:]):
            if 1 < b - a <= max_gap:
                da, db = tr['dets'][a], tr['dets'][b]
                ca = (da['b'][:2] + da['b'][2:]) / 2; cb = (db['b'][:2] + db['b'][2:]) / 2
                for t in range(a + 1, b):
                    sh = (ca + (cb - ca) * (t - a) / (b - a) - ca).astype(np.int32)
                    p = da['p'] + sh
                    new[t].append(dict(p=p, c=c, s=min(da['s'], db['s']), b=bbox(p), filled=True)); stats['filled'] += 1
    return new, stats


def dedup(dets, shape):
    dets = sorted(dets, key=lambda d: -d['s'])
    keep = []
    for d in dets:
        if any(iou_box(d['b'], k['b']) > 0.5 and
               (lambda a, b: (a & b).sum() / max((a | b).sum(), 1))(mask_of(d['p'], shape), mask_of(k['p'], shape)) > 0.6
               for k in keep):
            continue
        keep.append(d)
    return keep


def sam_refine(sam, img, dets):
    if not dets:
        return dets, 0
    r = sam(img, bboxes=[list(d['b']) for d in dets], verbose=False)[0]
    n = 0
    for d, xy in zip(dets, r.masks.xy):
        if len(xy) < 3:
            continue
        ms = r.masks.data  # noqa
        p = cv2.approxPolyDP(xy.astype(np.float32).reshape(-1, 1, 2), 1.0, True).reshape(-1, 2).astype(np.int32)
        if len(p) < 3:
            continue
        a, b = mask_of(p, img.shape), mask_of(d['p'], img.shape)
        if (a & b).sum() / max((a | b).sum(), 1) >= 0.6:
            d['p'] = p; n += 1
    return dets, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=f'{ROOT}/work/runs/round2/weights/best.pt')
    ap.add_argument('--sets', nargs='+', default=['ezyZip', 'ezyZip-2', 'ezyZip-3'])
    ap.add_argument('--out', default=f'{ROOT}/work/auto')
    ap.add_argument('--limit', type=int, default=0, help='only first N frames per video (testing)')
    a = ap.parse_args()
    model, sam = YOLO(a.model), SAM(f'{ROOT}/work/sam2.1_b.pt')
    gt = {int(re.search(r'mov-(\d+)_jpg', f).group(1)): f for f in glob.glob(f'{ROOT}/ezyZip-4/train/labels/*.txt')}
    for s in a.sets:
        files = sorted(glob.glob(f'{ROOT}/{s}/train/*.jpg'), key=lambda f: int(re.search(r'mov-(\d+)_jpg', f).group(1)))
        if a.limit:
            files = files[:a.limit]
        print(s, len(files), flush=True)
        frames = detect(model, files, 0.25)
        frames, st = temporal(frames)
        print('  temporal', st, flush=True)
        od = f'{a.out}/{s}'
        for k in ['train/images', 'train/labels', 'visualized']:
            os.makedirs(f'{od}/{k}', exist_ok=True)
        rows, nsam, nstack = [], 0, 0
        for t, (f, dets) in enumerate(zip(files, frames)):
            img = cv2.imread(f); h, w = img.shape[:2]
            stem = os.path.splitext(os.path.basename(f))[0]
            idx = int(re.search(r'mov-(\d+)_jpg', f).group(1))
            if s == 'ezyZip' and idx in gt:            # human ground truth wins
                dets = []
                for ln in open(gt[idx]):
                    v = ln.split()
                    p = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
                    dets.append(dict(p=p, c=int(v[0]), s=1.0, b=bbox(p)))
                src = 'human'
            else:
                dets = dedup(dets, img.shape)
                cl, n = stacked_L_fix(img.shape, [d['p'] for d in dets], [d['c'] for d in dets]); nstack += n
                for d, c in zip(dets, cl):
                    d['c'] = c
                dets, n = sam_refine(sam, img, dets); nsam += n
                for d in dets:
                    d['c'] = pin_length_class(img.shape, d['p'], d['c'])
                drop = set(isolated_pins([d['p'] for d in dets], [d['c'] for d in dets]))
                dets = [d for i, d in enumerate(dets) if i not in drop]
                src = 'auto'
            lines = [f"{d['c']} " + ' '.join(f'{x / w:.6f} {y / h:.6f}' for x, y in d['p']) for d in dets]
            open(f'{od}/train/labels/{stem}.txt', 'w').write('\n'.join(lines) + ('\n' if lines else ''))
            shutil.copy(f, f'{od}/train/images/{stem}.jpg')
            cv2.imwrite(f'{od}/visualized/{stem}.jpg',
                        draw(img, [d['p'] for d in dets], [d['c'] for d in dets], [d['s'] for d in dets], f'frame {idx:04d}'),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            cnt = np.bincount([d['c'] for d in dets], minlength=8) if dets else np.zeros(8, int)
            rows.append([s, os.path.basename(f), idx, src, len(dets), sum(1 for d in dets if d.get('filled')),
                         sum(1 for d in dets if d.get('prop'))] + cnt.tolist())
        print(f'  sam-refined masks {nsam}, stacked-L fixes {nstack}', flush=True)
        with open(f'{od}/detections_summary.csv', 'w', newline='') as fh:
            wr = csv.writer(fh)
            wr.writerow(['set', 'file', 'frame', 'source', 'n_obj', 'gap_filled', 'dark_proposals'] + NAMES)
            wr.writerows(rows)
        open(f'{od}/data.yaml', 'w').write(f"train: train/images\nval: train/images\nnc: 8\nnames: {NAMES}\n")


if __name__ == '__main__':
    main()
