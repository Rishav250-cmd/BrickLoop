"""Contact sheets to eyeball track propagation: data/debug/propagation_check/<class>.jpg

    python scripts/propagation_contact_sheets.py                 # every class with propagated labels
    python scripts/propagation_contact_sheets.py --classes black_gear --per-class 60

Per class: one row per human answer that propagated (largest first): the human crop (green border), then
propagated crops spread along its track (orange border = the detection said another class before, e.g. v4's
beam_1x5_yellow on the yellow pen), each tagged with session, key-frame offset and DINOv2 similarity to the
human crop. A wrong crop in a row means the walk followed the wrong object.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_config  # noqa: E402
from core.db import init_db  # noqa: E402

TILE = 112


def _tile(image_path, bbox, border, text):
    image = cv2.imread(str(image_path))
    if image is None:
        return np.zeros((TILE, TILE, 3), np.uint8)
    x1, y1, x2, y2 = (int(v) for v in json.loads(bbox))
    h, w = image.shape[:2]
    pad = max(12, (x2 - x1) // 4)
    crop = image[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    tile = cv2.resize(crop, (TILE, TILE)) if crop.size else np.zeros((TILE, TILE, 3), np.uint8)
    cv2.rectangle(tile, (0, 0), (TILE - 1, TILE - 1), border, 4)
    cv2.rectangle(tile, (0, TILE - 16), (TILE, TILE), (0, 0, 0), -1)
    cv2.putText(tile, text, (3, TILE - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1)
    return tile


def _vec(row):
    if row is None:
        return None
    v = np.frombuffer(row[0], np.float32, row[1]).astype(np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def sheets(con, out_dir: Path, classes=None, per_class: int = 48, per_row: int = 11, max_rows: int = 8) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = con.execute(
        """SELECT p.id, p.detection_id, p.class_id, c.name, p.propagated_from, h.detection_id AS human_det,
                  f.session, f.captured_at, f.frame_idx, f.image_path, d.bbox, d.class_id AS det_class
           FROM label p JOIN label h ON h.id=p.propagated_from JOIN part_class c ON c.id=p.class_id
           JOIN detection d ON d.id=p.detection_id JOIN frame f ON f.id=d.frame_id
           WHERE p.source='propagated' ORDER BY f.captured_at""").fetchall()
    by_class = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if classes and r["name"] not in classes:
            continue
        by_class[r["name"]][r["propagated_from"]].append(r)
    written = {}
    for name, sources in by_class.items():
        lines = []
        budget = per_class
        for origin, items in sorted(sources.items(), key=lambda kv: -len(kv[1]))[:max_rows]:
            human = con.execute("""SELECT d.id, d.bbox, f.image_path, f.session, f.frame_idx, f.captured_at FROM detection d
                                   JOIN frame f ON f.id=d.frame_id WHERE d.id=?""", (items[0]["human_det"],)).fetchone()
            hv = _vec(con.execute("SELECT vector, dimension FROM detection_embedding WHERE detection_id=?",
                                  (human["id"],)).fetchone())
            order = [f["id"] for f in con.execute("SELECT id FROM frame WHERE session=? ORDER BY captured_at, frame_idx",
                                                  (human["session"],))]
            hpos = order.index(con.execute("SELECT frame_id FROM detection WHERE id=?", (human["id"],)).fetchone()[0])
            tiles = [_tile(human["image_path"], human["bbox"], (60, 200, 60), f"HUMAN {human['session'][-6:]}")]
            k = max(1, min(per_row - 1, budget))
            for r in [items[i] for i in np.unique(np.linspace(0, len(items) - 1, k).astype(int))]:
                v = _vec(con.execute("SELECT vector, dimension FROM detection_embedding WHERE detection_id=?",
                                     (r["detection_id"],)).fetchone())
                sim = float(v @ hv) if v is not None and hv is not None else float("nan")
                fpos = order.index(con.execute("SELECT frame_id FROM detection WHERE id=?", (r["detection_id"],)).fetchone()[0])
                border = (0, 165, 255) if r["det_class"] not in (None, r["class_id"]) else (200, 200, 200)
                tiles.append(_tile(r["image_path"], r["bbox"], border, f"{fpos - hpos:+d} kf  sim {sim:.2f}"))
            budget -= len(tiles) - 1
            tiles += [np.zeros((TILE, TILE, 3), np.uint8)] * (per_row - len(tiles))
            header = np.zeros((18, TILE * per_row, 3), np.uint8)
            cv2.putText(header, f"{name}: human label {origin} -> {len(items)} propagated (session {human['session']})",
                        (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            lines += [header, np.hstack(tiles)]
            if budget <= 0:
                break
        path = out_dir / f"{name}.jpg"
        cv2.imwrite(str(path), np.vstack(lines))
        written[name] = {"path": str(path), "sources": len(sources), "labels": sum(len(v) for v in sources.values())}
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None)
    ap.add_argument("--classes", default=None)
    ap.add_argument("--per-class", type=int, default=48)
    ap.add_argument("--out", default=str(ROOT / "data/debug/propagation_check"))
    a = ap.parse_args()
    cfg = load_config()
    con = init_db(a.db or cfg["db_path"])
    from core.live import assign_splits
    from core.propagation import propagate
    assign_splits(con)
    propagate(con, config=cfg)
    for name, info in sheets(con, Path(a.out), a.classes.split(",") if a.classes else None, a.per_class).items():
        print(f"{name:18s} {info['labels']:5d} propagated labels from {info['sources']:3d} human answers -> {info['path']}")


if __name__ == "__main__":
    main()
