# Road Following - Fast Lap

Race-focused JetBot workflow: **collect on Jetson**, **train on Mac/Linux**,
**drive on Jetson**.

## Split of work (optimized layout)

| Step | Where | Tool |
|------|--------|------|
| Collect data | Jetson | `data_collection_fastlap.ipynb` |
| Package dataset | Jetson | `scripts/package_dataset.py` |
| Train model | **Mac M1 / Linux PC** | `scripts/train_fastlap.py` |
| Analyze laps | Mac/Linux | `telemetry/analyze_telemetry.py` |
| Drive + log | Jetson | `live_demo_fastlap.ipynb` |

Training on the Jetson is possible but slow and heats the board. Offloading training
is the default workflow.

---

## Folder layout

```
road_following_fastlap/
  data_collection_fastlap.ipynb
  train_model_fastlap.ipynb       # optional Jupyter wrapper; prefer CLI on Mac/Linux
  live_demo_fastlap.ipynb
  fastlap_train/                  # shared training library
  scripts/
    train_fastlap.py
    package_dataset.py
    validate_dataset.py
  requirements-train.txt          # install on Mac/Linux only
  datasets/                       # collected images (on Jetson, then copied)
  exports/                        # zip archives for transfer
  models/                         # .pth + .meta.json (copy back to Jetson)
  telemetry/
  README_fastlap.md
  BEGINNER_STEP_BY_STEP_GUIDE.md
```

---

## Quick start: train on Mac or Linux

### 1) On Jetson — collect and export

```bash
# In Jupyter: run data_collection_fastlap.ipynb, then:
cd ~/jetbot_CAVEDU/road_following_fastlap
python3 scripts/package_dataset.py ff_track1
# -> exports/ff_track1_<timestamp>.zip
```

Copy `exports/*.zip` to your Mac/PC (scp, USB, cloud).

### 2) On Mac / Linux — setup once

```bash
cd road_following_fastlap
python3 -m venv .venv && source .venv/bin/activate   # optional
pip3 install -r requirements-train.txt
```

Mac M1 uses **MPS** automatically. Linux with NVIDIA GPU uses **CUDA** if PyTorch sees it.

### 3) Unzip, validate, train

```bash
unzip -o exports/ff_track1_*.zip
python3 scripts/validate_dataset.py datasets/ff_track1
python3 scripts/train_fastlap.py --dataset ff_track1 --model aggressive_fastlap.pth --epochs 30
```

Optional faster training on GPU:

```bash
python3 scripts/train_fastlap.py --dataset ff_track1 --batch-size 32 --epochs 40
```

### 4) Deploy to Jetson

```bash
scp models/aggressive_fastlap.pth models/aggressive_fastlap.meta.json \
    jetbot@<JETSON_IP>:~/jetbot_CAVEDU/road_following_fastlap/models/
```

Run `live_demo_fastlap.ipynb` on the Jetson.

---

## Label format

```
ff_<X>_<Y>_<T>_<META>_<RUN>_<uuid>.jpg
```

See `BEGINNER_STEP_BY_STEP_GUIDE.md` for labeling and coverage matrix details.

---

## Benchmark + race day

Same as before: fixed battery band, lighting, 3 timed laps, log in
`telemetry/results_log.md`. Keep `safe_consistent.pth` and `aggressive_fastlap.pth`
in `models/`.

## Controller sliders (`live_demo_fastlap.ipynb`)

| Slider | What it does |
|--------|----------------|
| `base speed` | Minimum speed the bot tries to hold |
| `max speed` | Hard speed ceiling — start low |
| `throttle gain` | Scales model throttle into speed |
| `steering gain` | Steering strength |
| `steering kd` | Damping (reduces wobble) |
| `steering bias` | Fixes left/right drift |
| `corner caution` | Brakes when `\|x\|` (corner) is high |
| `conf threshold` | Below this stability, ease off throttle |
| `conf fallback` | Speed multiplier when confidence is low |

Full beginner walkthrough: **`BEGINNER_STEP_BY_STEP_GUIDE.md`**.
