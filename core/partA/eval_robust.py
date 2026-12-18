"""Evaluate a model on every work/robust/<condition> set.
Metrics: box/mask mAP50, mask mAP50-95, and % of frames where the per-class part counts
at conf 0.5 exactly match the ground truth (all 22 parts found with the right class).
usage: python eval_robust.py <weights> <tag>"""
import sys, os, glob, json
import numpy as np
from ultralytics import YOLO
ROB = r'D:/Downloads/Computer vision 2.0/work/robust'

def gt_counts(lbl):
    c = np.zeros(8, int)
    for line in open(lbl):
        if line.strip():
            c[int(line.split()[0])] += 1
    return c

if __name__ == '__main__':
    w, tag = sys.argv[1], sys.argv[2]
    model = YOLO(w)
    res = {}
    for d in sorted(g for g in glob.glob(f'{ROB}/*/') if os.path.exists(g + 'data.yaml')):
        cond = os.path.basename(d.rstrip('/\\'))
        m = model.val(data=f'{d}data.yaml', split='val', imgsz=1280, batch=8, plots=False, verbose=False,
                      project=f'{ROB}/_runs', name=f'{tag}_{cond}', exist_ok=True)
        imgs = sorted(glob.glob(f'{d}images/*.jpg'))
        ok = 0
        for i in range(0, len(imgs), 16):
            for r in model.predict(imgs[i:i + 16], imgsz=1280, conf=0.5, verbose=False):
                pc = np.bincount(r.boxes.cls.cpu().numpy().astype(int), minlength=8)
                lbl = r.path.replace('\\', '/').replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
                ok += int((pc == gt_counts(lbl)).all())
        res[cond] = dict(box_map50=m.box.map50, mask_map50=m.seg.map50, mask_map=m.seg.map,
                         box_p=m.box.mp, box_r=m.box.mr, frames_correct=ok / len(imgs))
        print(cond, {k: round(v, 3) for k, v in res[cond].items()}, flush=True)
    json.dump(res, open(f'{ROB}/results_{tag}.json', 'w'), indent=1)
