# 🧱 BrickLoop

**Human-in-the-loop part detection for LEGO Technic: it finds parts it has never seen, asks you to label them, learns them, and detects them automatically once it is accurate enough.**

BrickLoop is built on a YOLO11-seg model trained on 8 LEGO Technic part classes. It adds a learning loop around that model:

1. **Discover**: finds objects the model doesn't know and asks *"New part found. Label it?"*
2. **Learn instantly**: a labelled part goes into an embedding-based prototype memory and is suggested again within seconds, with no retraining.
3. **Retrain**: the detector is fine-tuned in the background on all verified labels, with replay so old classes aren't forgotten.
4. **Promote**: a class becomes fully automatic only after it passes a measured accuracy gate.
5. **Correct**: fixes made on the dashboard update the model, so the same mistake isn't repeated.

> Status: ✅ 3-day build complete: the hidden blue pin was discovered, learned and promoted to AUTO (v4, gate 2/2). See [Results](#results-day-3).

---

## How it works

```
 video / camera frame
        │
        ▼
 ┌──────────────┐   known parts    ┌──────────────────┐
 │ YOLO11-seg + │ ───────────────▶ │  Live view       │
 │ ByteTrack    │                  │  (dashboard)     │
 └──────┬───────┘                  └────────▲─────────┘
        │ class-agnostic proposals          │ suggestions
        ▼                                   │
 ┌──────────────┐  embeddings  ┌────────────┴─────┐
 │ Novelty      │ ───────────▶ │ Prototype memory │◀── labels & corrections
 │ detector     │              │ (DINOv2 + kNN)   │
 └──────┬───────┘              └──────────────────┘
        │ novel clusters                    ▲
        ▼                                   │
 "New part found. Label it?" ──▶ verified labels ──▶ Retrain (with replay)
                                                     │
                                                     ▼
                                              Promotion gate ──▶ AUTO
```

### Class lifecycle

`UNKNOWN → LABELLED → LEARNING → CANDIDATE → AUTO`

A class that drops below target after corrections is **demoted** back to `LEARNING`.

### Promotion gate (defaults)

| Criterion | Target |
|---|---|
| Verified instances | ≥ 30, from ≥ 2 videos/sessions |
| Precision and recall (new class) | ≥ 0.95 on a held-out, human-verified split |
| Existing classes | No class drops more than 2 points |
| Confusion with look-alikes | < 2% |
| Stability | Passes on 2 retrains in a row |

---

## Classes

| Class | Colour | Per frame |
|---|---|---|
| `friction_pin_2L` | black | 4 |
| `frictionless_pin_2L` | grey | 4 |
| `long_friction_pin_3L` | blue | 2 |
| `axle_pin_3L` | black | 3 |
| `L_beam_2x4_black` | black | 2 |
| `L_beam_3x5_yellow` | yellow | 2 |
| `beam_1x7_yellow` | yellow | 2 |
| `beam_1x5_yellow` | yellow | 3 |

In the demo, `long_friction_pin_3L` is hidden from the base model **M0** and treated as a brand-new part.

---

## Project structure

```
brickloop/
├── core/
│   ├── db.py            # SQLite schema and helpers
│   ├── infer.py         # YOLO + tracking + blur filter + caching
│   ├── embedder.py      # DINOv2-small crop embeddings
│   ├── prototypes.py    # Prototype memory (FAISS kNN) + ignore list
│   ├── novelty.py       # Unknown-object proposals, novelty test, clustering
│   └── partA/           # Reused Part A modules (feats, blur_check, augmentation)
├── app/
│   └── dashboard.py     # Streamlit dashboard (Day 2)
├── train/
│   ├── build_dataset.py # Verified labels + replay → YOLO dataset (Day 3)
│   ├── retrain.py       # Background fine-tuning (Day 3)
│   └── gate.py          # Promotion gate and deploy/rollback (Day 3)
├── scripts/
│   ├── make_holdout_dataset.py  # Builds the dataset without the hidden class
│   ├── train_m0.py              # Trains base model M0 (run on Colab/GPU)
│   └── replay.py                # Replays videos through the loop
├── tests/
├── data/                # NOT in git: datasets, weights, cache, hitl.db
├── config.yaml
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/<your-username>/brickLoop.git
cd brickLoop
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Edit `config.yaml` to point at your weights and datasets:

```yaml
weights: data/weights/best.pt      # full 8-class model
m0_weights: data/weights/m0.pt     # model without the hidden class
datasets:
  - data/annotations/ezyZip
  - data/annotations/ezyZip-2
  - data/annotations/ezyZip-3
hidden_class: long_friction_pin_3L
device: mps                        # mps (Apple Silicon), cuda, or cpu
novelty_threshold: 0.73
suggest_threshold: 0.60
keyframe_step: 6
blur_threshold: 0.47
```

> Weights and data are not stored in the repo. Download them from the [Releases](../../releases) page or the shared drive link, and put them in `data/`.

---

## Usage

```bash
# 1. Build the dataset with the hidden class removed
python scripts/make_holdout_dataset.py

# 2. Train base model M0 (best on a GPU / Colab)
python scripts/train_m0.py --model yolo11m-seg.pt --imgsz 1280 --epochs 20

# 3. Replay a video through the loop
python scripts/replay.py --video ezyZip

# 4. Launch the dashboard (Day 2)
streamlit run app/dashboard.py

# 5. Run tests
pytest -q
```

Expected output of step 3:

```
frame 12  known: 20  novel clusters: 1
NEW PART FOUND: cluster 1 at frame 12
...
```

---

## Day 2 - how to run

```bash
# Start the dashboard (M0 is the default model)
streamlit run app/dashboard.py

# Simulate a GT-guided user in an isolated data/sim copy
python scripts/simulate_user.py --video ezyZip-2 --reset
python scripts/simulate_user.py --video ezyZip --reset

# Plot cumulative clicks and class-status intervals
python scripts/plot_clicks.py --video ezyZip-2
python scripts/plot_clicks.py --video ezyZip
```

The simulation writes `data/sim/<video>_timeline.csv` and
`data/sim/<video>_summary.json`. `--reset` recreates that video's simulation
database and prototype copy without changing the dashboard database.

The ezyZip-2 main demo simulation completed with:

| Video | Total clicks | Confirm | Label | Not a part | Verified labels | Frame reached 10 / 25 / 50 | Pending retrains | Label noise |
|---|---:|---:|---:|---:|---:|---|---|---:|
| ezyZip-2 | 124 | 98 | 2 | 24 | 202 | 24 / 72 / 144 | 10, 25, 50, 100, 200 | 0 |

Day 2 is accepted for the ezyZip-2 demo flow. Suggestions use a colour hint as
a second opinion alongside prototype similarity, following the Part A
colour-and-shape rules.

## Results (Day 3)

The blue `long_friction_pin_3L` is hidden from M0 and plays the new part. Everything below is measured
on the gate's **held-out frames**: the last 10% of each video (193 frames, 386 blue pins), never
trained on. Matching uses mask IoU ≥ 0.5 at confidence 0.5, and classes are compared by name.

### Gate history

| Model | Training data | New-class P / R | Worst old-class drop | Gate |
|---|---|---|---|---|
| v1 | 13 frames (26 pins), 1 video (ezyZip-2) | 1.000 / **0.316** | 0.038 (beam_1x5 P) | **FAIL**: learned one scene (recall 0 on ezyZip and ezyZip-3) |
| v2 | 80 frames from 3 videos, 120 replay; known-part labels not cleaned | 1.000 / 1.000 | **0.324** (L_beam_3x5 P) | **FAIL**: old classes dropped, ezyZip only |
| v3 | clean frames only (80 from 2 videos), 250 replay, freeze=10, SGD lr0 0.002, 15 epochs | 1.000 / 1.000 | 0.001 | **PASS 1/2** (stability) |
| v4 | same data as v3, seed 1 | 1.000 / 1.000 | 0.001 | **PASS 2/2 → AUTO** |

**Why v2 failed.** In v2, the ezyZip frames' known-part labels were taken from stored detections. In
that database, best.pt's outlines carried M0's class ids (a `core/infer.py` persistence issue), so
257 of 540 known-part labels had the wrong class. v3 takes known-part labels from a fresh M0 run. It
also keeps a frame only if it isn't blurred and M0's parts plus the verified pins equal the full
22-part legend (the Part A rule).

### v4 vs M0, per class (held-out frames)

| Class | v4 P | v4 R | M0 P | M0 R |
|---|---:|---:|---:|---:|
| friction_pin_2L | 1.000 | 1.000 | 1.000 | 1.000 |
| frictionless_pin_2L | 0.999 | 1.000 | 1.000 | 1.000 |
| **long_friction_pin_3L** | **1.000** | **1.000** | n/a | n/a |
| axle_pin_3L | 1.000 | 1.000 | 1.000 | 1.000 |
| L_beam_2x4_black | 1.000 | 1.000 | 1.000 | 1.000 |
| L_beam_3x5_yellow | 1.000 | 0.816 | 1.000 | 0.816 |
| beam_1x7_yellow | 1.000 | 1.000 | 1.000 | 1.000 |
| beam_1x5_yellow | 1.000 | 1.000 | 1.000 | 1.000 |

Confusion of the blue pin with other classes is 0. The L_beam_3x5 recall of 0.816 is the same for both
models: one L-beam in ezyZip-3 that M0 never detects, so it isn't a regression.

### Blue pin per video (v4, held-out frames)

| Video | Frames | Blue pins | TP | FP | FN | P | R |
|---|---:|---:|---:|---:|---:|---:|---:|
| ezyZip | 61 | 122 | 122 | 0 | 0 | 1.000 | 1.000 |
| ezyZip-2 | 61 | 122 | 122 | 0 | 0 | 1.000 | 1.000 |
| ezyZip-3 | 71 | 142 | 142 | 0 | 0 | 1.000 | 1.000 |

**ezyZip-3 recall is 1.000 even though v4 had no ezyZip-3 blue-pin training frames.** The consistency
check rejected all of them, because of the L-beam M0 misses. Compare v1, which scored recall 0 on
every video it hadn't seen.

### Novelty detection (M0 + FastSAM + colour blobs)

| Video | False questions after ignore simulation | Recall | First found frame |
|---|---:|---:|---:|
| ezyZip | 34 | 0.646 | 0 |
| ezyZip-2 | 7 | 0.926 | 0 |
| ezyZip-3 | 9 | 0.500 | 0 |

### Simulated user (ground-truth guided, every 6th frame)

| Run | Clicks | Confirm | Label | Not a part | Verified blue-pin labels | Label noise |
|---|---:|---:|---:|---:|---:|---:|
| ezyZip-2 (Day 2) | 124 | 98 | 2 | 24 | 202 | 0 |
| + ezyZip-3 (same DB) | 132 | 118 | 0 | 14 | 236 | 0 |
| + ezyZip (same DB) | 218 | 132 | 1 | 85 | 164 | 0 |

On ezyZip-3, no new label was needed: the class and its prototypes carried over from ezyZip-2.

### End-to-end demo (`scripts/run_demo.py`, ezyZip-2)

![clicks timeline](docs/img/clicks_timeline.png)

| Phase | Frames | Clicks | Notes |
|---|---:|---:|---|
| Discover → label → suggestions (M0) | 13 (frames 0–72) | 21 (2 label, 10 confirm, 9 not a part) | 26 verified labels, noise 0; 25-label trigger at frame 72 |
| Retrains at the trigger | — | 0 | v1 FAIL, v2 FAIL, v3 PASS 1/2, v4 PASS 2/2 → v4 deployed, class AUTO |
| AUTO with v4 | 88 (frames 78–600) | **4** (all "Not a part" novelty questions) | blue pin P = R = **1.000** (176/176, 0 FP; box IoU ≥ 0.5) |

v4 trained on some ezyZip-2 frames. Among the post-AUTO frames it never saw (37 frames, plus 10
held-out gate frames), it found all 94 blue pins with 0 false positives.

### Comparison with the earlier loop simulation (report section 26)

| `long_friction_pin_3L` | Clicks until AUTO | Verified labels | Retrains |
|---|---:|---:|---:|
| Report simulation (Part A) | 13 | 10 | 1 |
| BrickLoop demo (this build) | 21 | 26 | 4 (2 failed, 2 passed) |

The live loop needs more clicks than the report's idealised simulation. It adds real novelty proposals
(9 false questions before AUTO), a 25-label trigger instead of 10, and a stricter gate: a multi-video
held-out test, an old-class regression check, and 2 consecutive passes. After AUTO, the user is asked
only 4 times in the remaining 88 frames.

## Known limitations

- **ezyZip false questions.** Hand movement and blur bursts create false novelty clusters: 34 false
  questions on ezyZip, and "Not a part" is the largest click type there.
- **Colour hint is only a second opinion.** It sits alongside prototype similarity (Part A colour and
  shape rules), not as a classifier of its own.
- **The simulated user is never wrong.** Answers come from ground truth, so label noise is 0. A real
  user makes mistakes, and the review/correct tools aren't stress-tested here.
- **Single scene.** Three videos of the same table, part set and lighting. The gate's test frames come
  from the same videos as the training frames (only later in time), so they measure generalisation in
  time, not to new scenes.
- **Training runs on Google Colab.** MPS training crashes on the Mac; inference and the gate run
  locally.
- **One hidden L-beam.** M0 never detects one L_beam_3x5 in ezyZip-3. Every frame there fails the
  exact-part-set check, so ezyZip-3 contributed no blue-pin training frames.
- **Stale detections in `core/infer.py`.** When a frame already has detections from another model,
  only the class ids are updated. The demo and dataset builder work around this; the dashboard does not.

## How to run the demo

```bash
# end-to-end replay with the stored v1-v4 gate results (isolated DB in data/demo/; about 15 min on MPS)
python scripts/run_demo.py --video ezyZip-2 --use-trained --device mps
#   -> data/demo/timeline.csv, data/demo/summary.json, data/demo/clicks_timeline.png
python scripts/run_demo.py --chart-only            # redraw the chart only

# live dashboard walkthrough (docs/demo_script.md): isolated copies, data/hitl.db untouched
python scripts/prepare_live_demo.py                # prints the two streamlit commands (ports 8501/8502)
```

Retraining a new candidate:

```bash
python train/build_dataset.py --videos all --db data/sim/ezyZip-2/hitl.db --name v3_clean --clean --replay 250 --zip
# Colab: notebooks/retrain_colab.ipynb (ARCHIVE / BASE / OUT / NAMES in the first cell) -> data/weights/vNa.pt, vNb.pt
python scripts/register_model.py --weights data/weights/vN.pt --dataset data/retrain/v3_clean
python train/gate.py --model data/weights/vN.pt --baseline data/weights/m0.pt   # PASS 2/2 -> AUTO + deploy
```

Live-camera retrain (docs/live_camera.md). **Round live_gear1 / v5 used a provisional test set:**
- Three whole camera sessions were held out (never trained on). Their ground truth is human + propagated labels.
- The gate decided on that table, with the human-only table reported alongside.
- A provisional PASS deploys only after `train/gate.py ... --approve`.

```bash
python train/build_dataset.py --source live --classes yellow_cap,black_gear,red_cylinder,yellow_pen,brown_cylinder \
    --name live_gear1 --provisional-test --zip
# Colab: notebooks/retrain_colab.ipynb (BASE v4.pt) -> data/weights/v5a.pt, v5b.pt
python scripts/register_model.py --weights data/weights/v5a.pt --dataset data/retrain/live_gear1 --parent current
python train/gate.py --model data/weights/v5a.pt --baseline data/weights/v4.pt   # then v5b; live gate (new classes by name); PROVISIONAL PASS -> --approve
```

### Architecture

```
 frames ─▶ core/infer.py (YOLO M0/vN + ByteTrack, blur gate, cache) ─▶ SQLite (core/db.py)
              │ known parts                          ▲ labels / confirms / corrections
              ▼                                      │
 core/novelty.py (FastSAM + blobs ─▶ filters ─▶ DINOv2+HSV ─▶ clusters) ─▶ app/dashboard.py
              │ embeddings                           │ "New part found" · suggestions · Models tab
              ▼                                      │
 core/prototypes.py (FAISS) ◀── core/suggest.py ─────┘
              │ verified labels (≥ 30, ≥ 2 videos)
              ▼
 train/build_dataset.py (clean frames + inpainted replay) ─▶ Colab notebook ─▶ data/weights/vN.pt
              ▼
 scripts/register_model.py ─▶ train/gate.py (held-out P/R, old-class drop, confusion, 2× stability)
              ▼ PASS
 class AUTO · model deployed · config current_model
```

## Roadmap

- [x] **Day 1: Core backend.** SQLite schema, inference + tracking + cache, DINOv2 embeddings, prototype memory, novelty detection, replay script
- [x] **Day 2: Dashboard (accepted for ezyZip-2).** Streamlit live view, new-parts inbox (*Label it / Not a part / Later*), review & correct, "confirm all in frame", bulk-fix similar, class manager, click counter, GT-guided click simulation
- [x] **Day 3: Learning loop.** Dataset builder with replay and consistency check, Colab retraining, promotion gate (by class name, per video, stability), AUTO promotion, end-to-end demo, click-cost chart

## Day 1 - how to run

```bash
# Seed the known-class prototype memory; the hidden class is excluded
python scripts/seed_prototypes.py

# Replay key frames and report novel clusters against ground-truth labels
python scripts/replay.py --video ezyZip

# Compare nearby novelty thresholds
python scripts/tune_threshold.py

# Run the core tests
pytest -q
```

When `data/weights/m0.pt` is absent, replay uses `best.pt` and treats `long_friction_pin_3L` as unknown.

**Future work:** React dashboard, FastAPI + WebSocket, PostgreSQL / MinIO, Redis + Celery labelling queue, MLflow model registry, TensorRT edge deployment, drift monitoring, user roles and review.

---

## Background results (Part A)

| Metric | Value |
|---|---|
| Frames auto-annotated with the exact 22-part set | 1,841 / 1,912 (96.3%) |
| Human-labelled test set (264 parts) | 264 / 264 correct, mask mAP50 = 1.00 |
| Held-out frames (4,246 parts) | 4,246 / 4,246 correct at conf 0.5 |
| Robustness | Round 4 holds accuracy under dark, warm and cool light; round 3 drops to 0–2% |

The earlier simulation of the loop showed:

| Hidden part | Clicks until AUTO | Verified labels | Retrains |
|---|---|---|---|
| `long_friction_pin_3L` (distinctive) | 13 | 10 | 1 |
| `axle_pin_3L` (look-alike) | 433 | 402 | 6 |
| `axle_pin_3L`, **no replay** | never promoted (910 clicks total) | n/a | 6, all failed |

**Takeaways:** replay is essential, look-alike parts cost far more labels than distinctive ones, and the gate correctly blocks promotion of models that aren't accurate yet.

---

## Tech stack

Ultralytics YOLO11-seg · ByteTrack · DINOv2 · FAISS · HDBSCAN · SAM 2 (optional) · SQLite · Streamlit · PyTorch (MPS / CUDA)

## License

MIT
