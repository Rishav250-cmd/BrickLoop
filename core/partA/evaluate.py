"""Evaluate a model on the human-labelled test split and the pseudo-labelled val split.
Saves confusion matrices, P/R/F1/PR curves (Ultralytics plots) and a metrics JSON."""
import json, sys
from ultralytics import YOLO

if __name__ == '__main__':
    model_path, data, out = sys.argv[1], sys.argv[2], sys.argv[3]
    m = YOLO(model_path)
    res = {}
    for split in ['test', 'val']:
        r = m.val(data=data, split=split, imgsz=1280, batch=8, conf=0.001, iou=0.6, plots=True,
                  project=out, name=split, exist_ok=True, verbose=True)
        names = r.names
        res[split] = {
            'box': {'P': r.box.mp, 'R': r.box.mr, 'mAP50': r.box.map50, 'mAP50-95': r.box.map},
            'mask': {'P': r.seg.mp, 'R': r.seg.mr, 'mAP50': r.seg.map50, 'mAP50-95': r.seg.map},
            'per_class_mask': {names[int(c)]: {'P': float(r.seg.p[i]), 'R': float(r.seg.r[i]),
                                               'mAP50': float(r.seg.ap50[i]), 'mAP50-95': float(r.seg.ap[i])}
                               for i, c in enumerate(r.seg.ap_class_index)},
            'per_class_box': {names[int(c)]: {'P': float(r.box.p[i]), 'R': float(r.box.r[i]),
                                              'mAP50': float(r.box.ap50[i]), 'mAP50-95': float(r.box.ap[i])}
                              for i, c in enumerate(r.box.ap_class_index)},
            'confusion_matrix': r.confusion_matrix.matrix.tolist(),
        }
        # confusion matrix at the deployment threshold (conf=0.5)
        r5 = m.val(data=data, split=split, imgsz=1280, batch=8, conf=0.5, iou=0.6, plots=True,
                   project=out, name=f'{split}_conf0.5', exist_ok=True, verbose=False)
        res[split]['confusion_matrix_conf0.5'] = r5.confusion_matrix.matrix.tolist()
    json.dump(res, open(f'{out}/metrics.json', 'w'), indent=2)
    for s in res:
        print(s, {k: round(v, 4) for k, v in res[s]['mask'].items()}, {k: round(v, 4) for k, v in res[s]['box'].items()})
