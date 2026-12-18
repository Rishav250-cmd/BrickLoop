"""Post-process: an object labelled as a pin but more than twice a pin's area is not a pin.
If it is yellow -> beam (1x7 / 1x5 by length). Redraws and re-summarises changed frames."""
import csv, glob, os, re, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import feats
from predict import draw, NAMES

EXP = [1600, 1800, 2600, 2280, 5470, 8700, 8285, 6476]
root = sys.argv[1]
for s in ['ezyZip', 'ezyZip-2', 'ezyZip-3']:
    od = f'{root}/{s}'
    rows = list(csv.reader(open(f'{od}/detections_summary.csv')))
    head, rows = rows[0], rows[1:]
    nfix = 0
    for r in rows:
        if r[3] == 'human':
            continue
        stem = os.path.splitext(r[1])[0]
        lf = f'{od}/train/labels/{stem}.txt'
        img = None
        out, changed = [], False
        for ln in open(lf):
            v = ln.split(); c = int(v[0])
            p = (np.array(v[1:], float).reshape(-1, 2) * [1620, 1080]).astype(np.int32)
            if c in (0, 1, 2, 3) and cv2.contourArea(p) > 2 * EXP[c]:
                img = cv2.imread(f'{od}/train/images/{stem}.jpg') if img is None else img
                f = feats(img, p)
                if 12 <= f['hue'] <= 35:
                    c = 6 if (f['ar'] > 5.4 or f['L'] > 210) else 7
                    changed = True; nfix += 1
            out.append((c, p))
        if changed:
            open(lf, 'w').write('\n'.join(f'{c} ' + ' '.join(f'{x / 1620:.6f} {y / 1080:.6f}' for x, y in p) for c, p in out) + '\n')
            cv2.imwrite(f'{od}/visualized/{stem}.jpg', draw(img, [p for _, p in out], [c for c, _ in out], [1] * len(out),
                                                             f'frame {int(r[2]):04d}'), [cv2.IMWRITE_JPEG_QUALITY, 88])
            cnt = np.bincount([c for c, _ in out], minlength=8)
            r[7:] = [str(x) for x in cnt]
    with open(f'{od}/detections_summary.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(head); w.writerows(rows)
    print(s, 'oversized pins relabelled as beams:', nfix)
