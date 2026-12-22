"""Rename user-created classes to snake_case: "Black Gear" -> black_gear, "Brown_Cylinder" -> brown_cylinder.

    python scripts/rename_classes.py --dry-run        # show the mapping
    python scripts/rename_classes.py                  # config db_path (BRICKLOOP_DB), plus data/live/latest/*.json

Only classes that are not model classes (names of m0 / best / current_model) are renamed; AUTO model classes
such as friction_pin_2L keep their spelling. Class ids do not change, so labels, prototypes (keyed by id),
retrain label files (ids) and clusters stay valid; manifests built afterwards carry the new names.
New names typed in the dashboard are normalised the same way (core.db.canonical_class_name).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_config  # noqa: E402
from core.db import canonical_class_name, init_db  # noqa: E402


def model_class_names(cfg: dict) -> set[str]:
    from train.live_dataset import model_names

    out = set()
    for key in ("m0_weights", "weights", "current_model"):
        w = Path(cfg.get(key) or "")
        w = w if w.is_absolute() else ROOT / w
        if w.is_file():
            out |= set(model_names(w))
    return out


def rename_plan(connection, protected: set[str]) -> dict[str, str]:
    names = [r[0] for r in connection.execute("SELECT name FROM part_class")]
    plan = {}
    for name in names:
        if name in protected:
            continue
        new = canonical_class_name(name)
        if new and new != name:
            plan[name] = new
    targets = list(plan.values())
    clashes = {n for n in targets if targets.count(n) > 1 or (n in names and n not in plan)}
    if clashes:
        raise SystemExit(f"Renaming would merge classes into existing names: {sorted(clashes)}; merge them by hand first")
    return plan


def rename(connection, plan: dict[str, str], live_dir: Path | None = None) -> None:
    for old, new in plan.items():
        connection.execute("UPDATE part_class SET name=? WHERE name=?", (new, old))
    connection.commit()
    for path in (live_dir or ROOT / "data/live").glob("latest/*.json"):
        text = path.read_text()
        try:
            data = json.loads(text)
        except ValueError:
            continue

        def fix(value):
            if isinstance(value, dict):
                return {plan.get(k, k): fix(v) for k, v in value.items()}
            if isinstance(value, list):
                return [fix(v) for v in value]
            return plan.get(value, value) if isinstance(value, str) else value

        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(fix(data)))
        tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    db = Path(a.db or cfg["db_path"])
    con = init_db(db if db.is_absolute() else ROOT / db)
    plan = rename_plan(con, model_class_names(cfg))
    for old, new in plan.items():
        print(f"  {old!r:24s} -> {new}")
    if not plan:
        print("All class names are already snake_case.")
    elif a.dry_run:
        print("(dry run: nothing changed)")
    else:
        rename(con, plan)
        print(f"Renamed {len(plan)} classes in {db}")


if __name__ == "__main__":
    main()
