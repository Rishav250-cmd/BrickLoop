"""Prepare isolated dashboard copies for the live demo (docs/demo_script.md).

    python scripts/prepare_live_demo.py

Creates
  data/demo/live/   fresh DB (7 known classes, blue pin unknown) + known-class prototypes -> discovery part
  data/demo/final/  copy of the finished run_demo.py DB (v1-v4 gate history, blue pin AUTO) -> gate/AUTO part
Neither touches data/hitl.db or data/prototypes. Run scripts/run_demo.py --use-trained first.
"""
from __future__ import annotations
import shutil, sqlite3, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from core.config import load_config
from core.db import init_db


def copy_db(src: Path, dst: Path):
    s, d = sqlite3.connect(src), sqlite3.connect(dst)
    try: s.backup(d)
    finally: d.close(); s.close()


def main():
    cfg = load_config(); demo = ROOT / "data/demo"
    if not (demo / "hitl.db").exists(): raise SystemExit("Run: python scripts/run_demo.py --video ezyZip-2 --use-trained")
    for name in ("live", "final"):
        out = demo / name
        if out.exists(): shutil.rmtree(out)
        (out / "prototypes").mkdir(parents=True)
    init_db(demo / "live/hitl.db").close()
    shutil.copy2(Path(cfg["prototypes_dir"]) / "prototypes.npz", demo / "live/prototypes/prototypes.npz")
    copy_db(demo / "hitl.db", demo / "final/hitl.db")
    shutil.copy2(demo / "prototypes/prototypes.npz", demo / "final/prototypes/prototypes.npz")
    for name, port in (("live", 8501), ("final", 8502)):
        print(f"BRICKLOOP_DB=data/demo/{name}/hitl.db BRICKLOOP_PROTOTYPES=data/demo/{name}/prototypes "
              f"BRICKLOOP_CACHE=data/demo/{name}/cache streamlit run app/dashboard.py --server.port {port}")


if __name__ == "__main__": main()
