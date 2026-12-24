# BrickLoop — notes for Claude sessions

Human-in-the-loop part detector for LEGO Technic parts. YOLO11m-seg (Ultralytics) + a novelty /
instant-learning loop + retraining + a promotion gate. Days 1–2 (backend, dashboard, simulation)
are done; Day 3 is the learning loop (dataset → Colab retrain → register → gate).

## Rules
- **Never modify `data/annotations/` or `data/weights/`** (read-only ground truth and models).
  New retrained weights are downloaded into `data/weights/vN.pt` by the user, not by Claude.
- **Never train on the Mac** (MPS training crashes). Training happens on Google Colab via
  `notebooks/retrain_colab.ipynb`. Inference/evaluation on MPS is fine.
- Ask before installing large packages.
- Read README.md, config.yaml, core/, train/, scripts/, app/ before changing anything.

## Stack
Python, Ultralytics YOLO11m-seg + ByteTrack, FastSAM + colour-blob proposals, DINOv2-small + HSV
embeddings, FAISS prototype memory, SQLite, Streamlit, PyTorch (MPS locally, CUDA on Colab), pytest.

## Models and classes
- `data/weights/m0.pt` = **M0**, 7 classes, trained WITHOUT `long_friction_pin_3L` (blue pin), which
  plays the "new, unknown part". M0's class ids are shifted (ids ≥ 2 are one lower than below).
- `data/weights/best.pt` = full 8-class model (reference only, not used in the loop).
- `data/weights/vN.pt` = retrained 8-class candidates (v1 failed the gate: blue-pin recall 0.316).
- 8-class order (always compare models **by class name**, never by id):
  `friction_pin_2L, frictionless_pin_2L, long_friction_pin_3L, axle_pin_3L, L_beam_2x4_black,
  L_beam_3x5_yellow, beam_1x7_yellow, beam_1x5_yellow`

## Folders
- `core/` — db.py (SQLite schema), infer.py (YOLO + tracking + blur + cache), embedder.py,
  prototypes.py (FAISS memory), novelty.py (proposals → filters → novelty → clusters),
  suggest.py (new-class suggestions), actions.py / corrections.py (label, confirm, relabel),
  partA/ (reused Part A modules, e.g. `light_bg_aug.lighting`).
- `app/dashboard.py` — Streamlit dashboard; `app/live_camera.py` — its "Live camera" tab.
  `core/camera_worker.py` — live camera worker process (tracking + key-frame novelty thread);
  `core/live.py` — live actions (suppression, relabel to new name, missed part, splits); colours in `core/colors.py`.
  `core/belt_controller.py` (ESP8266 relay, `SimBeltController`) + `core/belt_supervisor.py` (stop rule, freeze list,
  watchdog, belt_event log) — conveyor stop on a new part (docs/live_camera.md section 6).
- `train/` — build_dataset.py, gate.py, retrain.py (local training: do NOT use on the Mac).
- `scripts/` — simulate_user.py, register_model.py, replay.py, seed_prototypes.py, plot_clicks.py, …
- `notebooks/retrain_colab.ipynb` — Colab fine-tuning of BASE (current_model) on a dataset zip: two seeds -> vNa/vNb;
  checks nc/NAMES order, old ids unchanged, train labels for every new class (no hard-coded class counts).
- `data/` (not in git): annotations/ (3 videos: ezyZip, ezyZip-2, ezyZip-3, YOLO polygon GT),
  m0_dataset/ (M0's 7-class train/val; val = last 10% of each video), hitl.db (dashboard DB,
  model_version registry), sim/ (simulation DBs), retrain/ (dataset snapshots + zips), gate/.

## Held-out test frames (gate)
Last 10% of each video: frame index > floor(0.9 · max index), from `data/annotations/<video>`.
These frames are never trained on: build_dataset.py excludes them from new-class frames and replay.

## How to run
```bash
streamlit run app/dashboard.py                                  # dashboard (M0 default)

# simulated GT-guided user (isolated DB in data/sim/<sim-dir>/)
python scripts/simulate_user.py --video ezyZip-2 --reset        # fresh sim DB
python scripts/simulate_user.py --video ezyZip-3 --sim-dir ezyZip-2   # continue same DB/class/prototypes

# build a retraining dataset (enforces >= 30 verified instances from >= 2 videos)
python train/build_dataset.py --videos all --db data/sim/ezyZip-2/hitl.db --name v3_clean --clean --replay 250 --zip
#   -> data/retrain/v3_clean/ (+ manifest.json) and data/retrain/v3_clean.zip
#   --clean keeps only non-blurred frames whose M0 known parts + verified pins == config part_legend
python scripts/diagnose_dataset.py --dataset data/retrain/v3_clean   # audit labels vs GT (sim only)

# train on Colab: upload the zip + the base model (current_model) to My Drive, set ARCHIVE/BASE/OUT/NAMES in the first code cell
# of notebooks/retrain_colab.ipynb, run all, download vN.pt into data/weights/

python scripts/register_model.py --weights data/weights/v3.pt --dataset data/retrain/v3_clean   # --dataset required
python train/gate.py --model data/weights/v2.pt --baseline data/weights/m0.pt   # needs registration

# demo (isolated DBs under data/demo/, never data/hitl.db)
python scripts/run_demo.py --video ezyZip-2 --use-trained --device mps   # timeline, summary, chart
python scripts/prepare_live_demo.py        # live/final dashboard copies; see docs/demo_script.md
# config overrides: BRICKLOOP_DB, BRICKLOOP_PROTOTYPES, BRICKLOOP_CACHE

# live camera (own process; dashboard "Live camera" tab starts/stops it and shows data/live/latest/)
python -m core.camera_worker --source 0                        # Mac camera (needs camera permission)
python -m core.camera_worker --source data/annotations/ezyZip-2 --loop   # folder / video file / RTSP-HTTP URL
#   writes data/live/latest/{frame.jpg,detections.json,status.json,keyframe.json} atomically; stop: Ctrl+C or data/live/stop.flag
#   every live_analyze_every s a sharp key frame -> data/live/frames/<session>/ + DB (frame.source='camera',
#   video 'camera-<session>'), novelty (FastSAM+blobs), suggestions, suppression; --analysis off|sync|thread
#   it writes to config db_path (data/hitl.db) -> use BRICKLOOP_DB/PROTOTYPES/CACHE for experiments
#   work area: config live_roi {source_key: [x1,y1,x2,y2] normalised} (dashboard writes it; --roi overrides)
#   learned background: data/live/background/<source>/background.npz + suppression rows reason='background'
#   (--learn-background N, or the dashboard button); proposal gate = core/live.py ProposalGate

# retrain from live labels (docs/live_camera.md): clean-frame rule + data rule (>= 30 train inst, >= 2 sessions)
python train/build_dataset.py --source live --check                     # report only
python train/build_dataset.py --source live --name live_gear1 --zip     # -> data/retrain/live_gear1(.zip, _live_test/)
#   Colab: notebooks/retrain_colab.ipynb (BASE = current_model, seeds 0/1 -> v5a.pt, v5b.pt)
python scripts/register_model.py --weights data/weights/v5a.pt --dataset data/retrain/live_gear1 --parent current
python train/gate.py --model data/weights/v5a.pt --baseline data/weights/v4.pt   # then v5b; new classes by name -> live gate
python -m core.camera_worker --source 0 --weights data/weights/v5b.pt  # PREVIEW a candidate, nothing deployed

# conveyor belt stop (config belt.*; belt starts STOPPED, Resume only from the dashboard)
python -m core.camera_worker --source 0 --belt sim               # simulated ESP; --belt auto|<port> for hardware
python scripts/belt_demo.py --source data/annotations/ezyZip-2   # replay as a moving belt, report -> data/demo/belt/

pytest -q
```

## Gate (report section 17)
- New class precision and recall ≥ 0.95 on held-out frames (also reported per video).
- No old class drops > 2 points vs the M0 baseline (matched by name; M0 has no blue pin → n/a).
- Confusion (new class ↔ other classes, misses excluded) < 2%.
- Stability: passes on `gate_consecutive` (2) retrains in a row.
- Data rule before training: ≥ 30 verified new-class instances from ≥ 2 videos.

## Known pitfalls
- Belt (core/belt_supervisor.py): heartbeats only via BeltController.feed() from the worker's render loop (frame +
  fresh YOLO + analysis alive); never call allow_run() except for a dashboard Resume command; runtime.close() must stay
  first in the worker's finally. Novel-object features travel in result["features"] (feature_idx), never in
  keyframe.json / detections.json.
- Live camera: the worker and the dashboard share the DB, prototypes.npz and novel_clusters.json across
  processes. Writes are atomic (tmp + os.replace) and a stored labelled/ignored cluster status is never
  overwritten by the novelty upsert; keep it that way when touching core/novelty.py or core/prototypes.py.
- Live splits are time blocks per session and class (core/live.py assign_splits; 'gap' frames around a test block
  are unused); exported frames get frame.split_locked=1 and never move. Live datasets keep the base model's class
  order and append new classes; gate_live compares by name. The worker hot-swaps the model on a config
  current_model change (unless started with --weights) or data/live/reload.flag.
- Live clean-frame rule (train/live_dataset.py LiveAuditor) applies answers retroactively: ignored-cluster members
  (session JSON + DB example ids) and proposals/unverified detections matching the ignore memory (0.80) are
  background. v4 detects the conveyor rail bolt as frictionless_pin_2L: such matches become hard negatives.
  Pending answers (Live camera tab) = train/live_dataset.pending_frames + core/live.answer_pending_frame.
- Track propagation (core/propagation.py): label.source='propagated' (verified=0, propagated_from -> human label,
  ON DELETE CASCADE) + propagated_background; derived data, recomputed by propagate() (dashboard actions, export,
  undo). Count for training/data rule, never written on test/gap frames. Human counts (n_verified, verified=1)
  exclude them. AUTO detections overlapping a human/propagated label of another class get no label.
- User class names are snake_case (core.db.canonical_class_name; scripts/rename_classes.py).
- Provisional test (`build_dataset.py --source live --provisional-test`, used for round live_gear1/v5): whole sessions
  -> frame.split='ptest' (propagation writes there too), `<name>_provisional_test/` = human + propagated GT; the gate
  decides on it, stores "PROVISIONAL pass", and deploys only with `gate.py --approve` (or Models-tab Approve).
- Gate: new classes = candidate names minus baseline names (never ids); stability key = sorted new classes +
  '@' + dataset name (train/gate.py stability_key_for), so earlier rounds never count. The old 8-class heldout path
  only serves the blue-pin round. v5a/v5b were once auto-deployed by that path and revoked (gate_live.revoke_deploy).
  Old classes on live frames have no labels in the live test sets: train/gate_review.py old_class_reference compares the
  candidate with the baseline's own detections (conf >= 0.7, unlabelled objects) on the test frames and on camera sessions
  not in the dataset (gate_live.unseen_live_rows); losses are kept / corrected / suppressed / unexplained, only
  unexplained count. Label conflicts (old-class test label exported from a model guess, candidate says a new class) are
  excluded from scores until answered in Test review (core/live_testset.answer_label_conflict); the gate reads test
  labels' current class from the DB (gate_review.LiveTruth). gate_live.run(gate_dir=...) -> tests never write data/gate.
- Live test split: >= live_test_target (20) human test instances per new class from >= 2 sessions, else the live
  build refuses. Dashboard "Test review" tab (app/test_review.py) + core/live_testset.py (progress, whole-session or
  time-block moves to test, split_locked=2 manual / 1 export, release_dataset). Sessions are static scenes: blocks
  inside a session are near-duplicates of its train frames; prefer whole sessions or a new recording.
- Live camera pipeline (core/camera_worker.py run_threaded, the dashboard always uses it): capture / YOLO / render
  threads + MJPEG server (core/live_stream.py) in the worker; key-frame analysis in a spawned process
  (core/analysis_process.py, LatestQueue of 1 from core/live_pipeline.py). Files/folders without --pipeline threaded
  (tests) use the old sequential loop. Live-only novelty settings come from camera_worker.live_novelty_config
  (strict DINOv2 AND HSV ignore/background rules, containment exception, 3 sightings in 4 s, fates per proposal);
  replay and train/live_dataset.py keep the old rules (live_suppress_similarity 0.85, ignore 0.80).
- Live key frames (~1/s) are near-duplicates: labelling one cluster verifies every sighting (e.g. 98 labels
  for 2 pins in 49 key frames), so n_verified / retrain triggers rise much faster than in replay.
- `core/infer.py` `_persist`: if a frame already has detections (e.g. from another model in a copied
  DB), it only UPDATEs `class_id` by `embedding_idx`, leaving the old polygons. The ezyZip frames in
  `data/sim/ezyZip-2/hitl.db` carry best.pt polygons with M0 classes. build_dataset.py therefore takes
  known-class labels from a fresh M0 prediction, never from stored detections.
- Ultralytics ignores `lr0` when `optimizer='auto'`; the notebook sets `optimizer='SGD'` explicitly.
- M0 never detects one L_beam_3x5_yellow in ezyZip-3 (19/20 known parts), so `--clean` rejects all
  ezyZip-3 frames (`--tolerate-missing 1` would allow them).
