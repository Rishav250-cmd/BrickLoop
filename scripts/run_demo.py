"""Run the end-to-end ezyZip-2 demo using the previously gated model versions."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MPL_CACHE = ROOT / "data" / "demo" / ".mpl-cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from core.config import load_config
from core.db import init_db
from core.novelty import box_iou
from scripts.replay import ground_truth_class_boxes, resolve_video
from scripts.simulate_user import simulate


def gate_history(db_path: Path) -> list[dict]:
    connection = sqlite3.connect(db_path)
    try:
        rows = connection.execute(
            "SELECT id,weights_path,gate_result,metrics_json FROM model_version ORDER BY id"
        ).fetchall()
    finally:
        connection.close()
    history = []
    for version in range(1, 5):
        weights = ROOT / "data" / "weights" / f"v{version}.pt"
        row = next((r for r in rows if Path(r[1]).resolve() == weights.resolve()), None)
        report_path = ROOT / "data" / "gate" / f"model_{row[0]}_report.json" if row else None
        report = json.loads(report_path.read_text()) if report_path and report_path.is_file() else {}
        decision = report.get("decision", {})
        history.append({
            "version": f"v{version}",
            "weights": str(weights.relative_to(ROOT)),
            "gate": "PASS" if decision.get("passed") else "FAIL",
            "gate_result": row[2] if row else None,
            "label": ("PASS" if decision.get("current_pass") else "FAIL")
                     + (f" {decision.get('stability_count', 0)}/{decision.get('stability_required', 2)}" if decision.get("current_pass") else "")
                     + (" → AUTO" if decision.get("passed") else ""),
            "dataset": (json.loads(row[3] or "{}").get("registration") or {}).get("dataset_snapshot") if row else None,
            "current_pass": bool(decision.get("current_pass")),
            "stability": f"{decision.get('stability_count', 0)}/{decision.get('stability_required', 2)}",
            "reasons": decision.get("reasons", []),
            "report": str(report_path.relative_to(ROOT)) if report_path else None,
        })
    if any(not (ROOT / item["weights"]).is_file() for item in history):
        raise FileNotFoundError("Expected v1.pt through v4.pt under data/weights")
    if any(item["report"] is None for item in history):
        raise FileNotFoundError("Stored gate reports for v1-v4 were not found under data/gate")
    return history


def seed_gate_history(db_path: Path, history: list[dict], hidden: str) -> dict:
    """Copy the recorded gate decisions into the isolated demo database and deploy v4 there."""
    connection = sqlite3.connect(db_path)
    try:
        parent = connection.execute("SELECT id FROM model_version ORDER BY id DESC LIMIT 1").fetchone()
        parent_id = parent[0] if parent else None
        v4_candidate = None
        for item in history:
            report = json.loads((ROOT / item["report"]).read_text())
            cur = connection.execute("""INSERT INTO model_version(parent_id,weights_path,metrics_json,gate_result,deployed_at)
                VALUES(?,?,?,?,CASE WHEN ?='v4' THEN CURRENT_TIMESTAMP END)""",
                                (parent_id, str(ROOT / item["weights"]), json.dumps(report),
                                 item["gate_result"] or item["gate"].lower(), item["version"]))
            parent_id = cur.lastrowid
            if item["version"] == "v4":
                v4_candidate = report["candidate"][hidden]
        if v4_candidate is None:
            raise RuntimeError("Stored v4 report has no new-class metrics")
        connection.execute("""INSERT INTO part_class(name,colour,status,n_verified,precision,recall)
            VALUES(?, 'blue', 'AUTO', 0, ?, ?)
            ON CONFLICT(name) DO UPDATE SET status='AUTO',precision=excluded.precision,recall=excluded.recall""",
                           (hidden, v4_candidate["precision"], v4_candidate["recall"]))
        connection.commit()
        return {"precision": v4_candidate["precision"], "recall": v4_candidate["recall"]}
    finally:
        connection.close()


def remaining_metrics(db_path: Path, video_dir: Path, video: str, hidden: str,
                      class_names: list[str], first_frame: int, conf: float = .5) -> dict:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute("""SELECT f.image_path,f.frame_idx,d.class_id,d.bbox,d.confidence
            FROM frame f JOIN detection d ON d.frame_id=f.id
            WHERE f.video=? AND f.frame_idx>=? AND d.source='model' AND d.deleted=0
            ORDER BY f.frame_idx,d.id""", (video, first_frame)).fetchall()
        rows = [r for r in rows if r["class_id"] is None or float(r["confidence"]) >= conf]
        hidden_row = connection.execute("SELECT id FROM part_class WHERE name=?", (hidden,)).fetchone()
        hidden_id = int(hidden_row[0]) if hidden_row else None
        by_frame: dict[int, list[list[float]]] = {}
        image_by_frame: dict[int, str] = {}
        for row in rows:
            by_frame.setdefault(int(row["frame_idx"]), [])
            image_by_frame[int(row["frame_idx"])] = row["image_path"]
            if row["class_id"] == hidden_id:
                by_frame[int(row["frame_idx"])].append(json.loads(row["bbox"] or "[]"))
        tp = fp = fn = 0
        for frame_idx, path in image_by_frame.items():
            truth = [box for name, box in ground_truth_class_boxes(
                video_dir, {"image_path": path}, class_names) if name == hidden]
            predicted = by_frame.get(frame_idx, [])
            used: set[int] = set()
            for gt in truth:
                match = max(((box_iou(gt, pred), i) for i, pred in enumerate(predicted) if i not in used),
                            default=(0.0, -1))
                if match[0] >= .5:
                    tp += 1
                    used.add(match[1])
                else:
                    fn += 1
            fp += len(predicted) - len(used)
        return {"frames": len(image_by_frame), "tp": tp, "fp": fp, "fn": fn,
                "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
                "iou_threshold": .5, "matching": "bounding-box IoU"}
    finally:
        connection.close()


def make_chart(rows: list[dict], history: list[dict], trigger_frame: int, path: Path) -> None:
    frames = [int(row["frame"]) for row in rows]
    clicks = [int(row["clicks_so_far"]) for row in rows]
    if not frames:
        raise RuntimeError("Demo timeline is empty; no chart can be generated")
    colors = {"UNKNOWN": "#e5e7eb", "LABELLED": "#dbeafe", "LEARNING": "#dcfce7",
              "CANDIDATE": "#fef3c7", "AUTO": "#fed7aa"}
    fig, ax = plt.subplots(figsize=(12, 6.5))
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i]["class_status"] != rows[start]["class_status"]:
            end = frames[i] if i < len(rows) else frames[-1]   # run up to the next segment: no gaps
            ax.axvspan(frames[start], end, color=colors.get(rows[start]["class_status"], "#eee"), alpha=.85, lw=0)
            start = i
    ax.plot(frames, clicks, color="#2458a6", lw=2.5, label="Cumulative user clicks", zorder=3)
    trigger_click = next((int(row["clicks_so_far"]) for row in rows if int(row["frame"]) == trigger_frame), clicks[-1])
    # Retrains happen at the trigger (stored models, no training time): stack them down the trigger line.
    gap = max(clicks) * .085
    for index, item in enumerate(history):
        y = trigger_click - gap * (index + 1.3)
        color = "#16803c" if item["current_pass"] else "#bd3f2f"
        ax.scatter([trigger_frame], [y], s=60, color=color, edgecolor="white", linewidth=.8, zorder=5)
        ax.annotate(f"{item['version']}  {item['label']}", (trigger_frame, y), xytext=(9, -3),
                    textcoords="offset points", fontsize=9, color=color, fontweight="bold")
    ax.axvline(trigger_frame, color="#111827", lw=1.3, ls="--", label="25-label trigger")
    ax.set_title("BrickLoop ezyZip-2 demo · cumulative simulated clicks (retrain dots: gate result)")
    ax.set_xlabel("Video frame")
    ax.set_ylabel("Cumulative clicks")
    ax.grid(axis="y", alpha=.22)
    handles, labels = ax.get_legend_handles_labels()
    handles += [plt.Rectangle((0, 0), 1, 1, color=colors[name]) for name in colors]
    labels += list(colors)
    ax.legend(handles, labels, ncol=3, fontsize=8, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(video: str, use_trained: bool, step: int | None = None, device="cpu") -> dict:
    if not use_trained:
        raise SystemExit("This demo uses the stored trained versions; pass --use-trained.")
    config = load_config()
    video_dir = resolve_video(video, config)
    names = yaml.safe_load((video_dir / "data.yaml").read_text())["names"]
    history = gate_history(ROOT / config["db_path"])
    output = ROOT / "data" / "demo"
    output.mkdir(parents=True, exist_ok=True)
    db_path = output / "hitl.db"
    seed_db = output / "seed.db"
    if db_path.exists():
        raise SystemExit(f"{db_path} already exists. Move it aside or remove data/demo before running again.")
    seed_connection = init_db(seed_db)
    seed_connection.close()
    prototype_source = ROOT / config["prototypes_dir"] / "prototypes.npz"
    phase1 = simulate(video, reset=False, sim_dir=video, weights="m0", initial_db=seed_db,
                      prototype_source=prototype_source, output_dir=output,
                      stop_at_verified=25, timeline_name="timeline_before_auto.csv", step=step,device=device)
    before_path = output / "timeline_before_auto.csv"
    with before_path.open() as stream:
        before = list(csv.DictReader(stream))
    if not before or int(before[-1]["n_verified"]) < 25:
        raise RuntimeError("The simulated user did not reach the 25 verified-label trigger")
    trigger_frame = int(before[-1]["frame"])
    start_frame = trigger_frame + 1

    # Import the recorded sequence into only the isolated demo database, then deploy v4 there.
    v4_metrics = seed_gate_history(db_path, history, config["hidden_class"])
    connection = sqlite3.connect(db_path)
    try:
        connection.execute("PRAGMA foreign_keys=ON")   # drop the frames' detections/embeddings too
        connection.execute("DELETE FROM frame WHERE video=? AND frame_idx>=?", (video, start_frame))
        connection.execute("DELETE FROM novel_cluster")
        connection.commit()
    finally:
        connection.close()
    state_path = output / "cache" / video / "novel_clusters.json"
    state_path.unlink(missing_ok=True)
    phase2 = simulate(video, sim_dir=video, weights=str(ROOT / "data/weights/v4.pt"),
                      output_dir=output, start_frame=start_frame,
                      timeline_name="timeline_after_auto.csv", step=step,device=device)
    with (output / "timeline_after_auto.csv").open() as stream:
        after = list(csv.DictReader(stream))
    rows = before + after
    if not after:
        raise RuntimeError("No frames remained after the simulated AUTO promotion")
    for row in after:
        row["class_status"] = "AUTO"
    timeline_path = output / "timeline.csv"
    fields = ["frame", "clicks_so_far", "n_verified", "class_status", "model"]
    with timeline_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    v4 = next(item for item in history if item["version"] == "v4")
    if v4["gate"] != "PASS":
        raise RuntimeError("Stored v4 gate report does not say PASS; refusing to deploy it in the demo")
    post_auto_clicks = int(phase2["total_clicks"]) - int(phase1["total_clicks"])
    metrics = remaining_metrics(db_path, video_dir, video, config["hidden_class"], names, start_frame,
                                float(config["known_conf"]))
    summary = {
        "video": video,
        "new_class": config["hidden_class"],
        "verified_label_trigger": 25,
        "auto_at_frame": trigger_frame,
        "models": history,
        "deployment": {"version": "v4", "weights": "data/weights/v4.pt", "gate": "PASS", "stability": "2/2",
                       "new_class_precision": v4_metrics["precision"], "new_class_recall": v4_metrics["recall"]},
        "frames_before_auto": len(before),
        "frames_after_auto": len(after),
        "total_clicks": int(phase2["total_clicks"]),
        "clicks_before_auto": int(phase1["total_clicks"]),
        "clicks_after_auto": post_auto_clicks,
        "clicks_by_type_before_auto": phase1["clicks_by_type"],
        "clicks_by_type": phase2["clicks_by_type"],
        "verified_labels": phase2["verified_labels"],
        "label_noise": phase2["label_noise"],
        "remaining_new_class_metrics": metrics,
        "timeline_csv": str(timeline_path.relative_to(ROOT)),
        "chart_png": "data/demo/clicks_timeline.png",
        "isolated_database": str(db_path.relative_to(ROOT)),
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    make_chart(rows, history, trigger_frame, output / "clicks_timeline.png")
    print(json.dumps(summary, indent=2))
    return summary


def chart_only() -> None:
    output = ROOT / "data" / "demo"
    with (output / "timeline.csv").open() as stream: rows = list(csv.DictReader(stream))
    summary = json.loads((output / "summary.json").read_text())
    make_chart(rows, summary["models"], int(summary["auto_at_frame"]), output / "clicks_timeline.png")
    print(output / "clicks_timeline.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default="ezyZip-2")
    parser.add_argument("--use-trained", action="store_true", help="use stored v1-v4 gate results and deploy v4")
    parser.add_argument("--step", type=int, default=6, help="sample every Nth video frame")
    parser.add_argument("--device", default="cpu", help="inference device: cpu (default) or mps (faster; inference only)")
    parser.add_argument("--chart-only", action="store_true", help="redraw the chart from data/demo outputs")
    args = parser.parse_args()
    if args.chart_only: return chart_only()
    run(args.video, args.use_trained, args.step, args.device)


if __name__ == "__main__":
    main()
