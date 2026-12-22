# Live camera: from labels to a deployed model

This guide takes a part you labelled in the **Live camera** tab (e.g. a 16-tooth gear) through to a
retrained model running in the camera, without restarting it:

labels (2 sessions) → export → Colab → import → gate → deploy or roll back

## 1. Label in at least two sessions

Each start of the camera worker is a **session** (`camera-<YYYYMMDD_HHMMSS>`). The data rule needs, for
every new class, **≥ 30 verified train instances from ≥ 2 sessions**. Use two sessions with a different
placement or lighting: that is what makes the test split mean something.

- Set the **work area** (Live camera → Work area & background) before you record, and **Learn background**
  once with the belt empty. Proposals outside the work area or on the learned background never reach you.
- When the banner asks about a new part, answer it: **Label it** or **Not a part**. Clicking *Later* leaves the
  cluster open, and every key frame that holds one of its proposals is rejected from the dataset (see 2).
- Use **Confirm all** on a frozen frame to verify suggestions. Unconfirmed suggestions also block frames.
- **Pending answers** (Live camera tab, below the view) lists every key frame the clean-frame rule rejects,
  frames holding your labels first, with numbered boxes and the reason per object. Each frame has two buttons:
  - **Confirm all**: confirms every suggestion or unverified detection in that frame.
  - **Not a part**: marks every open proposal as background. A proposal that belongs to a novelty cluster
    ignores the whole cluster, which clears its other frames too.
- Answers count **retroactively**:
  - Every member of an ignored cluster is background on all past frames.
  - Any past proposal whose novelty feature matches the ignore memory now (the same 0.80 test the live filter
    applies, `live_ignore_similarity`) is background too.
  - A known-class detection that matches a "Not a part" (e.g. the rail bolt detected as `frictionless_pin_2L`)
    becomes a hard negative instead of a training label.

### Track propagation: one answer labels the whole track
Every confirm, label, relabel or "Not a part" is carried to the same object on the neighbouring key frames of
the session, forward and backward (core/propagation.py). The walk stops at any of these:
- a gap of more than 2 key frames without a match, or more than 6 s between matches;
- box IoU < 0.3 with the object's previous position (a detection with the same stored track id is preferred);
- DINOv2 similarity < 0.85 to the answered crop;
- a different human answer on the way.

When two answers reach the same object, the nearer one wins.

Propagated labels are stored as `label.source='propagated'` (`verified=0`), with `propagated_from` = the human
label; propagated "Not a part" goes to `propagated_background`.
- They count for training and the data rule.
- They are written on train frames only: the gate's test split stays human-verified.
- Undoing an answer removes what it propagated.
- They are recomputed (in under 0.2 s) after every answer in the Live camera tab and at every export, so
  they apply retroactively.

New parts have no ByteTrack id, because ByteTrack only tracks classes the model knows. Their tracks are followed
by IoU between key frames, and suggestions now get a novelty track id.

Class names typed by the user are stored in snake_case (`core.db.canonical_class_name`). Rename older ones
with `python scripts/rename_classes.py`.

### Train / test split (automatic)
Within each session, for each class, the last 20% of the key frames it appears in form one contiguous
**test block** (`live_test_fraction`). Key frames within 3 s of a block (`live_split_gap_s`) are **gap**
frames: near-duplicates of test frames, so they are neither trained nor tested. The rest are **train**.
Test frames are never trained on. Frames used by an export are locked: later labels cannot move them.

The **Classes** tab shows, per new class and session, the verified / train / test / gap / clean-train counts
and a **Retrain ready** badge. If a class is not ready, the badge says what is missing.

## 2. Export the retrain dataset

Use the dashboard: Classes → **Export retrain dataset**, or:

```bash
python train/build_dataset.py --source live --check                        # report only, writes nothing
python train/build_dataset.py --source live --name live_gear1 --zip        # all LABELLED/LEARNING classes
python train/build_dataset.py --source live --classes gear_16t --name live_gear1 --zip
```

**Clean-frame rule.** A train key frame is kept only if every stored object inside its work area is accounted for:
- a verified label;
- a confident detection (conf ≥ 0.5) of an AUTO class that is not suppressed;
- a "Not a part" answer;
- a proposal in an ignored (background) cluster.

Frames are rejected for any of these, and the report counts each reason per session:
- an unconfirmed suggestion;
- an open novel proposal;
- an unverified detection of a LEARNING class;
- a low-confidence detection;
- blur.

It also lists the clusters and suggestions that keep **labelled** frames out. Answer those, then check again.

**Labels:**
- verified polygons for new and corrected classes;
- confident AUTO detections for the other known parts;
- suppressed / "Not a part" objects get **no** label (hard negatives);
- up to 30 background frames: key frames with only hard negatives, plus learned empty frames.

Images are cropped to the work area.

**Replay:** 250 annotated frames spread over the 3 original videos, labelled by class name. The held-out last 10% is never used.

**Classes:** the base model's classes in its order, new classes appended. Old class ids never change.

**Augmentation:** new-class train frames ×2 plus one Part A lighting copy; 15% of them go to Ultralytics val.

**Data rule:** if a class has < 30 clean train instances or < 2 sessions, nothing is built and the
command says what is missing.

Output:
- `data/retrain/<name>/` with `manifest.json` (per session, per class, kept/rejected and why);
- `data/retrain/<name>.zip`, to upload;
- `data/retrain/<name>_live_test/`, the live test frames for the gate. These stay on the Mac and are **not** in the zip.

### Live test split: Test review tab
The gate needs **≥ 20 human-answered test instances per new class from ≥ 2 sessions** (`live_test_target`).
`build_dataset.py --source live` refuses to build below that.

Propagation never labels test frames, so open the dashboard's **Test review** tab:
- **Progress table:** clean test instances per class and session, plus instances still waiting in blocked test
  frames. Classes still short are highlighted.
- **Queue:** the blocked test frames one at a time, with every object numbered (crop and suggested class).
  Buttons: Confirm all, per object Confirm / Relabel / Not a part, Skip, Next.
- **Move to test:** when a class cannot reach the target from the existing test frames, it suggests what to move
  from train to test (`core/live_testset.py`):
  - A **whole session**, when every class in it keeps ≥ 30 train instances from ≥ 2 other sessions. Camera
    sessions are mostly static scenes, so only a separate session gives test frames that are not near-duplicates
    of train.
  - Otherwise a contiguous **time block** of key frames (never single frames), with a gap band around it and a
    warning when its crops look like the train frames left in that session.

Moved frames are locked (`split_locked = 2`) and lose their propagated labels. The best fix for a class seen in
only two sessions is one more short recording with the part in a new position.

An export locks its frames (`split_locked = 1`). Rebuild with `--overwrite`: this releases the old export's
locks, and is refused if that dataset was zipped or a model was registered on it.

### Provisional test mode (round live_gear1 / v5)
**The live_gear1 / v5 round used a provisional test set.** The Test review was skipped, so the gate decided on
labels that include propagated ones, not only human answers.

```bash
python train/build_dataset.py --source live --classes yellow_cap,black_gear,red_cylinder,yellow_pen,brown_cylinder \
    --name live_gear1 --provisional-test --zip           # --test-sessions a,b to choose the sessions yourself
```

- **Hold-out:** whole sessions are held out as test (frame split `ptest`). They are never trained on, and no gap
  band is needed. Their labels are human + propagated: propagation also writes on `ptest` frames.
- **Session choice:** the fewest, most recent sessions that give every new class ≥ `live_test_target`
  instances. The data rule must still pass on the remaining sessions. The output explains why fewer sessions
  don't work.
  - For live_gear1 that meant **3 sessions**: 20261222_122206, 20261222_151416 and 20261222_161856.
  - Two sessions are not enough: yellow_cap, yellow_pen and brown_cylinder each appear in exactly 3 sessions, and
    ≥ 2 of them must stay in train.
- **Output:** two test folders.
  - `<name>_live_test/`: human-verified ground truth. It holds the time-block test frames plus held-out frames
    where every object was answered by a human.
  - `<name>_provisional_test/`: the held-out sessions (human + propagated) plus the human test frames.
  - Neither folder is in the zip.
- **Gate:** it reports both tables and decides on the provisional one. It stores "PROVISIONAL pass/fail" in
  `model_version.gate_result`.
- **No auto-deploy:** a provisional PASS is not deployed. After checking the tables, run
  `python train/gate.py --test live+heldout --model data/weights/v5b.pt --approve`, or use the **Approve** button
  in Models. This sets AUTO, current_model and reload.flag.
- **After the round:** the held-out sessions stay locked until the dataset is released (`--overwrite` of a
  never-zipped dataset). Before the next promotion, build a human-verified test set (Test review, or a new
  recording) and gate on that.

Contact sheets for checking propagation: `python scripts/propagation_contact_sheets.py` writes
`data/debug/propagation_check/<class>.jpg`.

## 3. Train on Colab (never on the Mac)

Upload to the top level of My Drive:
- `data/retrain/<name>.zip`
- the model the camera runs now (config `current_model`, e.g. `data/weights/v4.pt`)

Open `notebooks/retrain_colab.ipynb` and set the first cell: `ARCHIVE = '<name>.zip'`, `BASE = 'v4.pt'`, `OUT = 'v5'`, and `NAMES` (the dataset's class order, printed by build_dataset).
Then Runtime → Run all.

It trains two candidates from the same base and data with seeds 0 and 1:
- settings: freeze 10, SGD lr0 0.002, 15 epochs, imgsz 1280, batch 4;
- it checks that the class list starts with the base model's classes;
- it saves `v5a.pt` and `v5b.pt` to My Drive, with run folders in `brickloop_runs/` (after a disconnect, run the resume cell).

Download both into `data/weights/`.

## 4. Import, gate and deploy

Dashboard: Classes → **Import trained models**. Pick the dataset and list `data/weights/v5a.pt` and
`data/weights/v5b.pt` in that order. For each model it runs:

```bash
python scripts/register_model.py --weights data/weights/v5a.pt --dataset data/retrain/live_gear1 --parent current
python train/gate.py --test live+heldout --model data/weights/v5a.pt     # baseline = the parent (current model)
```

**Gate** (every class compared by name):

| rule | test set |
|---|---|
| new class precision and recall ≥ 0.95, overall and in **every session** | live test split |
| no old class drops > 2 points in precision or recall vs the current model | 193 original held-out frames **and** live test split |
| new class ↔ other classes confusion < 2% | live test split |
| 2 consecutive metric passes for the same new-class set | v5a, then v5b |

A single good model is not enough: v5a can at best reach *stability 1/2*, and v5b passing too makes it **PASS**.

On **PASS** (v5b):
- the new classes become AUTO;
- `config.yaml` `current_model` is set to v5b;
- `data/live/reload.flag` is written.

The running camera worker sees the config change or the flag. Between two frames it loads the new model and warms it up, then swaps it in (tracks restart), and the overlay header shows **model v5b**. Nothing restarts.

On **FAIL**, nothing changes: the camera keeps the old model, and the Models tab lists the reasons with the per-class and per-session tables.

The full reports are also in `data/gate/model_<id>_report.json`.

## 5. Roll back

Use Models → **Roll back the last live deployment**. It:
- sets `current_model` back to the previous model;
- moves the promoted classes back to LEARNING;
- clears the deployment;
- writes `reload.flag`.

The camera swaps back within a second.

To force a model by hand in a running worker, write the flag yourself:
`echo '{"weights": "data/weights/v4.pt"}' > data/live/reload.flag`.
A worker started with an explicit `--weights` ignores config changes and follows only `reload.flag`.
