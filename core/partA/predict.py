"""Run a trained YOLO-seg model over image folders, write YOLO polygon labels,
annotated images (same colour scheme as the sample legend) and a per-image CSV."""
import argparse, csv, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import feats, rule_class
from dark_proposals import dark_proposals, stacked_L_fix
import cv2
import numpy as np
from ultralytics import YOLO

NAMES = ['friction_pin_2L', 'frictionless_pin_2L', 'long_friction_pin_3L', 'axle_pin_3L',
         'L_beam_2x4_black', 'L_beam_3x5_yellow', 'beam_1x7_yellow', 'beam_1x5_yellow']
# BGR colours taken from the sample legend (1..8)
COLORS = [(230, 40, 140), (80, 0, 255), (200, 255, 0), (0, 130, 255),
          (255, 120, 0), (220, 0, 255), (0, 225, 140), (0, 255, 255)]


def draw(img, polys, clss, confs, title):
    over = img.copy()
    for p, c in zip(polys, clss):
        cv2.fillPoly(over, [p], COLORS[c])
    out = cv2.addWeighted(over, 0.55, img, 0.45, 0)
    for p, c, s in zip(polys, clss, confs):
        cv2.polylines(out, [p], True, COLORS[c], 2, cv2.LINE_AA)
    cv2.putText(out, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    # legend with counts
    counts = np.bincount(np.array(clss, dtype=int), minlength=8) if len(clss) else np.zeros(8, int)
    panel = np.full((out.shape[0], 340, 3), 255, np.uint8)
    out = np.hstack([out, panel])
    x0, y0 = out.shape[1] - 330, 15
    cv2.putText(out, f'Annotations ({int(counts.sum())})', (x0, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    for i, n in enumerate(NAMES):
        y = y0 + 40 + i * 28
        cv2.rectangle(out, (x0, y), (x0 + 20, y + 20), COLORS[i], -1)
        cv2.putText(out, f'{n}', (x0 + 28, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(out, str(counts[i]), (out.shape[1] - 35, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--src', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--conf', type=float, default=0.5)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--no-vis', action='store_true')
    ap.add_argument('--refine', action='store_true', help='re-assign class with colour/shape rules (pseudo-labelling)')
    ap.add_argument('--dark-props', action='store_true', help='add missed black parts found by dark-blob proposals')
    ap.add_argument('--stacked-fix', action='store_true', help='relabel beam_1x5 touching an L_beam_3x5 as L_beam_3x5')
    a = ap.parse_args()
    model = YOLO(a.model)
    os.makedirs(f'{a.out}/labels', exist_ok=True)
    os.makedirs(f'{a.out}/images', exist_ok=True)
    rows = []
    stats = {'agree': 0, 'changed': 0, 'undecided': 0, 'fragment': 0}
    files = []
    for s in a.src:
        files += sorted(glob.glob(os.path.join(s, '*.jpg')))[::a.every]
    for i in range(0, len(files), 16):
        batch = files[i:i + 16]
        for f, r in zip(batch, model.predict(batch, imgsz=1280, conf=a.conf, retina_masks=True, verbose=False)):
            img = r.orig_img
            h, w = img.shape[:2]
            polys, clss, confs, lines = [], [], [], []
            if r.masks is not None:
                for xy, c, s in zip(r.masks.xy, r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                    if len(xy) < 3:
                        continue
                    p = xy.astype(np.float32).reshape(-1, 1, 2)
                    p = cv2.approxPolyDP(p, 1.5, True).reshape(-1, 2)
                    if len(p) < 3:
                        continue
                    c = int(c)
                    if a.refine:
                        rc = rule_class(feats(img, p.astype(np.int32)), c, float(s))
                        stats['agree' if rc == c else ('fragment' if rc == -2 else 'undecided' if rc < 0 else 'changed')] += 1
                        if rc >= 0:
                            c = rc
                        elif rc == -2 or s < 0.5:
                            continue
                    polys.append(p.astype(np.int32)); clss.append(int(c)); confs.append(float(s))
                    norm = ' '.join(f'{x / w:.6f} {y / h:.6f}' for x, y in p)
            if a.dark_props:
                for p in dark_proposals(img, polys):
                    rc = rule_class(feats(img, p))
                    if rc < 0 and cv2.contourArea(p) < 2600:
                        rc = 0                      # small dark blob seen end-on: 2L friction pin
                    if rc not in (0, 3, 4):
                        continue
                    polys.append(p.astype(np.int32)); clss.append(rc); confs.append(0.0); stats['dark_added'] = stats.get('dark_added', 0) + 1
            if a.stacked_fix:
                clss, nfix = stacked_L_fix(img.shape, polys, clss); stats['stacked_fixed'] = stats.get('stacked_fixed', 0) + nfix
            lines = [f'{c} ' + ' '.join(f'{x / w:.6f} {y / h:.6f}' for x, y in p) for p, c in zip(polys, clss)]
            stem = os.path.splitext(os.path.basename(f))[0]
            open(f'{a.out}/labels/{stem}.txt', 'w').write('\n'.join(lines) + ('\n' if lines else ''))
            if not a.no_vis:
                cv2.imwrite(f'{a.out}/images/{stem}.jpg', draw(img, polys, clss, confs, stem[:40]),
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
            cnt = np.bincount(np.array(clss, dtype=int), minlength=8) if clss else np.zeros(8, int)
            rows.append([os.path.basename(os.path.dirname(os.path.dirname(f))), os.path.basename(f), len(clss),
                         round(float(np.mean(confs)) if confs else 0, 4), round(float(np.min(confs)) if confs else 0, 4)]
                        + cnt.tolist())
        print(f'{min(i + 16, len(files))}/{len(files)}', flush=True)
    with open(f'{a.out}/summary.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['set', 'file', 'n_det', 'mean_conf', 'min_conf'] + NAMES)
        wr.writerows(rows)
    print('refine stats', stats)


if __name__ == '__main__':
    main()
