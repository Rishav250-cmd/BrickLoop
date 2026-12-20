# 🧱 BrickLoop

**Human-in-the-loop part detection for LEGO Technic: it finds parts it has never seen, asks you to label them, learns them, and detects them automatically once it is accurate enough.**

BrickLoop is built on a YOLO11-seg model trained on 8 LEGO Technic part classes. It adds a learning loop around that model:

1. **Discover**: finds objects the model doesn't know and asks *"New part found. Label it?"*
2. **Learn instantly**: a labelled part goes into an embedding-based prototype memory and is suggested again within seconds, with no retraining.
3. **Retrain**: the detector is fine-tuned in the background on all verified labels, with replay so old classes aren't forgotten.
4. **Promote**: a class becomes fully automatic only after it passes a measured accuracy gate.
5. **Correct**: fixes made on the dashboard update the model, so the same mistake isn't repeated.

> Status: 🚧 3-day build in progress. See [Roadmap](#roadmap).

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

## Known limitations

Novelty results on the current M0 / FastSAM setup:

| Video | False questions after ignore simulation | Recall | First found frame |
|---|---:|---:|---:|
| ezyZip | 34 | 0.646 | 0 |
| ezyZip-2 | 7 | 0.926 | 0 |
| ezyZip-3 | 9 | 0.500 | 0 |

Video 1 still produces false questions around hand movement and blur bursts.
Recall also remains low on video 3, so the results are not a deployment-quality
novelty measure.

On ezyZip, the blue pin is first labelled at frame 540 and “Not a part” is the
largest click type. Hand movement and blur bursts contribute to those repeated
false questions.

## Roadmap

- [x] **Day 1: Core backend.** SQLite schema, inference + tracking + cache, DINOv2 embeddings, prototype memory, novelty detection, replay script
- [x] **Day 2: Dashboard (accepted for ezyZip-2).** Streamlit live view, new-parts inbox (*Label it / Not a part / Later*), review & correct, "confirm all in frame", bulk-fix similar, class manager, click counter, GT-guided click simulation
- [ ] **Day 3: Learning loop.** Dataset builder with replay, background retraining, promotion gate, demotion, end-to-end demo, click-cost chart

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
