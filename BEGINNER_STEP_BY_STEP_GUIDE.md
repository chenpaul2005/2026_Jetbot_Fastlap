# JetBot Fast-Lap Beginner Guide (Step by Step)

This guide assumes you are **new to JetBot**. It uses an optimized workflow:

- **Jetson (the robot):** camera, motors, data collection, driving, telemetry
- **MacBook or Linux PC (stronger computer):** training and analysis

You do **not** need to train on the Jetson. That saves time and keeps the robot
cool for track work.

---

## 0) Big picture (read this first)

```text
[JETSON]  collect photos + labels  -->  zip dataset  -->  copy to laptop/PC
[MAC/PC]  train model (.pth)       -->  copy model back to Jetson
[JETSON]  live_demo drives the car using that .pth
[MAC/PC]  analyze telemetry CSVs to decide what data to add next
```

**Ethernet** between laptop and Jetson is great for Jupyter, file copy (`scp`),
and watching notebooks. **Driving** still runs on the Jetson (camera + motors are
wired to the bot).

---

## 1) What you need

### On the robot
- Jetson Nano JetBot with camera and motor driver working
- Battery charged
- Track to drive on

### On your Mac or Linux PC
- Python 3.8+ (3.10+ recommended)
- This folder: `jetbot_CAVEDU/road_following_fastlap/`
- Files from the bot: dataset zip and (later) telemetry CSVs

### Files in `road_following_fastlap/`

| File | Used on |
|------|---------|
| `data_collection_fastlap.ipynb` | Jetson |
| `live_demo_fastlap.ipynb` | Jetson |
| `scripts/train_fastlap.py` | Mac / Linux |
| `scripts/package_dataset.py` | Jetson (or Mac) |
| `scripts/validate_dataset.py` | Mac / Linux |
| `requirements-train.txt` | Mac / Linux |
| `train_model_fastlap.ipynb` | Mac / Linux (optional; same as CLI) |

---

## 2) Words you should know

| Term | Meaning |
|------|---------|
| **x, y** | Where the car should aim in the camera image |
| **throttle** | How fast it should go (0 = slow, 1 = fast) |
| **dataset** | Folder of labeled photos (`datasets/ff_track1/`) |
| **model (.pth)** | Trained brain the car loads at drive time |
| **run_tag** | Session id in filenames (`r1`, `morning`) for honest training splits |
| **telemetry** | CSV log of speed/steering each frame while driving |

---

## 3) One-time setup

### 3A) Jetson — open Jupyter

1. Power on JetBot, connect Ethernet to your laptop.
2. Find Jetson IP (on bot terminal: `hostname -I` or check your network).
3. On laptop browser: `http://<JETSON_IP>:8888` (password often `jetbot`).
4. Navigate to `jetbot_CAVEDU/road_following_fastlap/`.

### 3B) Mac or Linux — training environment (once)

Open Terminal on your **MacBook or home PC**:

```bash
cd path/to/jetbot_CAVEDU/road_following_fastlap
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip3 install -r requirements-train.txt
```

Check PyTorch sees your GPU:

```bash
python3 -c "import torch; print('cuda', torch.cuda.is_available()); print('mps', getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())"
```

- Mac M1/M2: `mps True` is what you want.
- Linux + NVIDIA: `cuda True` is what you want.
- CPU only still works; training is just slower.

---

## 4) Safety before every session

1. Wheels off ground until you understand motor cells.
2. Do not bump the camera mount between collect / train / race.
3. Same lighting and battery range when comparing lap times.
4. Know how to stop: run stop cells in notebook or lift the bot.

---

## 5) Collect data (Jetson only)

Open **`data_collection_fastlap.ipynb`** on the Jetson. Run cells top to bottom.

### 5.1 Settings

```python
dataset_path = 'ff_track1'   # your track name
run_tag = 'r1'               # change every session: r2, afternoon, etc.
```

**Important:** use a **new `run_tag`** each time you collect. Training on Mac uses
this to split train/test honestly.

### 5.2 Label each photo

1. Move bot (motor buttons) to a useful pose.
2. Drag **x / y** so the green dot is where the car should aim.
3. Set **throttle** for how fast it *should* go there:
   - Straight: 0.7–1.0
   - Corner entry: 0.2–0.5
   - Apex: 0.3–0.5
   - Exit: 0.5–0.8
4. Pick **phase**, **trajectory**, **recovery**.
5. Click **save**.

### 5.3 Coverage (better than “50 photos per corner”)

For each corner, try to include:

- Phases: entry, apex, exit (+ straights)
- Lines: inside, optimal, outside
- Recovery: normal + some drift/overshoot examples on purpose

**Target:** about 600–1500 varied images for a first model.

### 5.4 Package for your Mac/PC

After the “done collecting” cells, run the packaging cell. It creates:

`exports/ff_track1_<date>.zip`

Copy that zip to your Mac/Linux:

```bash
# From your laptop (replace IP and path):
scp jetbot@<JETSON_IP>:~/jetbot_CAVEDU/road_following_fastlap/exports/ff_track1_*.zip ~/Downloads/
```

Or use Jupyter’s file browser → right-click zip → Download.

Turn the Jetson fan off when done collecting.

---

## 6) Train on Mac or Linux (not on Jetson)

### 6.1 Unzip dataset

On Mac/Linux, inside `road_following_fastlap/`:

```bash
unzip -o ~/Downloads/ff_track1_*.zip
# Creates datasets/ff_track1/*.jpg
```

### 6.2 Validate before training

```bash
python3 scripts/validate_dataset.py datasets/ff_track1
```

Fix any “bad filename” errors. If you see “only one run_tag”, collect another
session with `run_tag = 'r2'` and add those images to the same folder.

### 6.3 Train

```bash
python3 scripts/train_fastlap.py \
  --dataset ff_track1 \
  --model aggressive_fastlap.pth \
  --epochs 30
```

What you should see:
- Lines like `epoch  0 | train steer ... | test steer ...`
- Test **steer** loss should generally go down.

Outputs:

- `models/aggressive_fastlap.pth`
- `models/aggressive_fastlap.meta.json` (training info)

**Optional names:**

```bash
# Safer, slower profile for race fallback
python3 scripts/train_fastlap.py --dataset ff_track1 --model safe_consistent.pth --epochs 25
```

### 6.4 Faster training tips

| Machine | Tip |
|---------|-----|
| Mac M1 | Default uses MPS; `--batch-size 32` if it fits |
| Linux NVIDIA | Install CUDA PyTorch; `--batch-size 32 --epochs 40` |
| Old laptop CPU | `--batch-size 8 --num-workers 0` (slow but works) |

### 6.5 Alternative: Jupyter on Mac

Open `train_model_fastlap.ipynb` in Jupyter on your Mac (same folder). Set the
same `dataset_path` / `model_file` and run all cells. It calls the same library as
the script.

---

## 7) Copy model back to Jetson

```bash
scp models/aggressive_fastlap.pth models/aggressive_fastlap.meta.json \
    jetbot@<JETSON_IP>:~/jetbot_CAVEDU/road_following_fastlap/models/
```

Confirm files exist on the bot in `models/`.

---

## 8) Drive on the track (Jetson only)

Open **`live_demo_fastlap.ipynb`** on the Jetson.

### 8.1 Settings

```python
model_file = 'models/aggressive_fastlap.pth'
telemetry_enabled = True
lap_tag = 'run1'
```

### 8.2 Safe starting sliders

- `max speed`: 0.25–0.35 (low first)
- `base speed`: 0.10–0.15
- `throttle gain`: 0.8–1.0
- `steering gain`: ~0.2
- `corner caution`: 0.5–0.7
- `conf threshold`: 0.3
- `conf fallback`: 0.5

### 8.3 Run

1. Place bot on start line.
2. Run cells until the “WARNING: moves the robot” cell.
3. Let it run 1–2 slow laps.
4. Run **stop** cell → saves `telemetry/run_<lap_tag>_*.csv`.

Increase `max speed` only after clean laps.

---

## 9) Measure lap times (Jetson + Mac)

### 9.1 Hand timing (official lap time)

1. One warm-up lap (not timed).
2. Three timed laps with stopwatch.
3. Write median time in `telemetry/results_log.md`.

Keep the same start point, battery band, and lighting every time.

### 9.2 Copy telemetry to Mac for analysis

```bash
scp jetbot@<JETSON_IP>:~/jetbot_CAVEDU/road_following_fastlap/telemetry/run_*.csv \
    ./telemetry/
```

On Mac/Linux:

```bash
python3 telemetry/analyze_telemetry.py telemetry/run_*.csv --segments 10
```

Read the output:
- **slowest segment** → where you lose time
- **least-confident segment** → where to collect more recovery data

### 9.3 Compare two models or configs

```bash
python3 telemetry/ab_compare.py \
  --a "telemetry/run_safe_*.csv" --a-name safe \
  --b "telemetry/run_aggr_*.csv" --b-name aggressive
```

---

## 10) Improvement loop (use every practice day)

```text
1. Drive 3 timed laps on Jetson → log in results_log.md
2. Copy telemetry → analyze on Mac → find worst segment
3. Collect MORE data for that segment only (new run_tag on Jetson)
4. Re-zip → train on Mac → scp .pth back
5. Re-test 3 laps — keep model only if median time improves AND crashes don't increase
```

---

## 11) Tuning order (live demo sliders)

Change **one** knob at a time, then 3 laps:

1. Wobble in corners → raise `corner caution` or `steering kd`
2. Too slow mid-corner → lower `corner caution` slightly
3. Slow exit → raise `throttle gain`
4. Slow straights → raise `max speed`

---

## 12) Common problems

| Problem | Fix |
|---------|-----|
| `Dataset not found` on Mac | Unzip into `datasets/ff_track1/` |
| `mps` False on Mac | Update macOS/PyTorch; or train on CPU (slower) |
| Model won't load on Jetson | Copy `.pth` to `models/`; must be 3-output fastlap model |
| Car fast but crashes | More corner/recovery data; raise `corner caution` |
| Car safe but slow | More straight + high-throttle labels; raise `max speed` slowly |
| Training looks great, driving bad | Use multiple `run_tag`s; check validate_dataset warning |

---

## 13) Race day checklist

**Before:**

- [ ] `aggressive_fastlap.pth` and `safe_consistent.pth` in Jetson `models/`
- [ ] Camera angle unchanged
- [ ] Battery in tested range, fan on, power mode m0
- [ ] One calibration lap

**During:**

- [ ] Start with safe profile if track is slippery or unknown
- [ ] Switch to aggressive only if stable

**After:**

- [ ] Copy telemetry to Mac for notes for next practice

---

## 14) Quick command cheat sheet

**Jetson — package data**

```bash
cd ~/jetbot_CAVEDU/road_following_fastlap
python3 scripts/package_dataset.py ff_track1
```

**Mac/Linux — train**

```bash
cd road_following_fastlap
pip3 install -r requirements-train.txt
python3 scripts/validate_dataset.py datasets/ff_track1
python3 scripts/train_fastlap.py --dataset ff_track1 --model aggressive_fastlap.pth
```

**Copy model to Jetson**

```bash
scp models/aggressive_fastlap.pth models/aggressive_fastlap.meta.json \
    jetbot@<JETSON_IP>:~/jetbot_CAVEDU/road_following_fastlap/models/
```

**Analyze on Mac/Linux**

```bash
python3 telemetry/analyze_telemetry.py telemetry/run_*.csv --segments 10
```

---

## 15) First goals

1. Collect `ff_track1` with at least two `run_tag`s (`r1`, `r2`).
2. Train on Mac/Linux, deploy, complete 3 clean laps at low speed.
3. Improve median lap time 5–10% while keeping crashes at zero.

You are now using the optimized split: **Jetson = body + eyes + hands**,
**Mac/PC = factory + pit crew**.
