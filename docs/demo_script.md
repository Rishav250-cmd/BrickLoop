# BrickLoop: 2-minute live demo

**Story:** the detector has never seen the blue `long_friction_pin_3L`. It notices the part, the user
labels it once, suggestions take over within seconds, and a gated retrain makes it fully automatic.

## Before the audience arrives (one-off, about 15 minutes)

```bash
python scripts/run_demo.py --video ezyZip-2 --use-trained --device mps   # skip if data/demo/hitl.db exists
python scripts/prepare_live_demo.py
```

Then start the two printed commands in two terminals and open both tabs:

- **Tab A (:8501), `data/demo/live`.** A fresh DB: 7 known classes, blue pin unknown. Used for discovery.
- **Tab B (:8502), `data/demo/final`.** The finished demo run: v1–v4 gate history, blue pin AUTO.

In Tab A's sidebar, set **Video = ezyZip-2**, **Model = m0**. Let the Live tab process the first frames
once (this warms the cache), then reload. Neither tab touches `data/hitl.db` or `data/prototypes`.

## Click path

| Time | Where | Click | Say |
|---|---|---|---|
| 0:00 | Tab A · **Live** | ▶ Play, then ⏸ after a few frames | "M0 knows 7 parts. The blue pin has no box: the model has never seen it." |
| 0:15 | Tab A · **New parts** | Open the top cluster | "Novelty detection grouped unknown objects across frames and asks: *New part found. Label it?*" |
| 0:25 | Tab A · New parts | **Label as: new class** → `long_friction_pin_3L` → **Label it** | "One label. The crops go straight into prototype memory, with no retraining." |
| 0:40 | Tab A · **Live** | Next ▶ a few frames | "Dashed blue boxes are suggestions from prototype memory, seconds after labelling." |
| 0:55 | Tab A · **Review** | **Confirm all in this frame** (2–3 frames) | "Each confirm is one click for the whole frame and becomes a verified label." |
| 1:10 | Tab A · **Classes** | Point at Status / Verified / Gate progress | "The class is LEARNING. At 25 verified labels a retrain is queued (Pending retrains)." |
| 1:25 | Tab B · **Models** | Scroll the gate history, open *v1 gate details* | "Each retrain must pass the gate on held-out frames. v1 learned one scene: recall 0.32, FAIL. v2 damaged old classes: FAIL. v3 passed; v4 passed again, so 2/2 stable." |
| 1:45 | Tab B · **Classes** | Point at `long_friction_pin_3L` = **AUTO** | "After two passing retrains, the part is promoted to AUTO." |
| 1:50 | Tab B · sidebar **Model = v4** → **Live** | ▶ Play | "v4 now detects the blue pin by itself. In the replay it asked only 4 more questions in 88 frames, with P = R = 1.0." |
| 2:00 | Show `docs/img/clicks_timeline.png` | | "21 clicks until AUTO, then the curve goes flat." |

## Numbers to have ready

- Before AUTO: 21 clicks (2 label, 10 confirm, 9 not a part), 26 verified labels, label noise 0.
- After AUTO: 4 clicks in 88 frames; blue pin P = R = 1.000 (176/176).
- Gate (held-out last 10% of each video, 193 frames): v4 blue pin P = R = 1.000 on all 3 videos, no
  old-class drop, confusion 0, stability 2/2.
- ezyZip-3 recall is 1.000 with no ezyZip-3 blue-pin training frames.

## If something goes wrong

- **No cluster in New parts:** Play a few more frames in Live (clusters need ≥ 3 members across ≥ 2 key
  frames), or lower the novelty threshold slider slightly.
- **Suggestions don't appear:** check Classes. The class must be LABELLED/LEARNING (suggestions stop at AUTO).
- **To reset Tab A:** rerun `python scripts/prepare_live_demo.py` and restart its streamlit.
