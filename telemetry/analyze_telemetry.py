#!/usr/bin/env python3
"""Analyze fast-lap telemetry CSV logs produced by live_demo_fastlap.ipynb.

Each row is one control tick with columns:
    t, x, y, throttle_pred, steering, speed_cmd, severity, confidence, left, right, lap

Usage:
    python3 analyze_telemetry.py telemetry/run_2026-06-02_14-30-00.csv
    python3 analyze_telemetry.py telemetry/*.csv --segments 12

The tool reports overall stats, splits the lap into N equal time/segment buckets,
and flags the slowest and least-confident segments so you know where to spend
your next data-collection effort. Plots are written next to the CSV if matplotlib
is available; otherwise a text summary is printed regardless.
"""
import argparse
import csv
import os
import sys
from glob import glob


def load(path):
    rows = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                rows.append({k: (float(v) if k != "lap" else v) for k, v in r.items()})
            except (ValueError, TypeError):
                # skip malformed / header-ish rows
                continue
    return rows


def fnum(rows, key):
    return [r[key] for r in rows if key in r and isinstance(r[key], float)]


def summarize(rows, path):
    if not rows:
        print("  (no usable rows)")
        return

    t = fnum(rows, "t")
    duration = (max(t) - min(t)) if len(t) > 1 else 0.0
    speed = fnum(rows, "speed_cmd")
    steer = fnum(rows, "steering")
    conf = fnum(rows, "confidence")
    sev = fnum(rows, "severity")

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    print("  ticks            : %d" % len(rows))
    print("  duration (s)     : %.2f" % duration)
    if duration > 0:
        print("  control rate (Hz): %.1f" % (len(rows) / duration))
    print("  speed_cmd avg/max: %.3f / %.3f" % (mean(speed), max(speed) if speed else 0))
    print("  |steering| avg   : %.3f" % mean([abs(s) for s in steer]))
    print("  confidence avg   : %.3f" % mean(conf))
    print("  severity avg     : %.3f" % mean(sev))

    # Approximate "distance" proxy = integral of speed over time. Lower time for
    # the same proxy distance => faster lap. Useful for relative comparisons.
    if len(t) > 1:
        dist = 0.0
        for i in range(1, len(rows)):
            dt = rows[i]["t"] - rows[i - 1]["t"]
            if 0 < dt < 1.0:
                dist += rows[i]["speed_cmd"] * dt
        print("  speed*time proxy : %.2f" % dist)


def segment_report(rows, n_segments):
    """Split run into equal-tick segments; flag slow / low-confidence ones."""
    if len(rows) < n_segments:
        return
    print("\n  per-segment (split into %d equal chunks):" % n_segments)
    print("  %-4s %-9s %-11s %-11s" % ("seg", "avg_speed", "avg_conf", "avg_|steer|"))
    size = len(rows) // n_segments
    seg_stats = []
    for s in range(n_segments):
        chunk = rows[s * size:(s + 1) * size] if s < n_segments - 1 else rows[s * size:]
        if not chunk:
            continue
        avg_speed = sum(c["speed_cmd"] for c in chunk) / len(chunk)
        avg_conf = sum(c["confidence"] for c in chunk) / len(chunk)
        avg_steer = sum(abs(c["steering"]) for c in chunk) / len(chunk)
        seg_stats.append((s, avg_speed, avg_conf, avg_steer))
        print("  %-4d %-9.3f %-11.3f %-11.3f" % (s, avg_speed, avg_conf, avg_steer))

    if seg_stats:
        slowest = min(seg_stats, key=lambda r: r[1])
        least_conf = min(seg_stats, key=lambda r: r[2])
        print("\n  >> slowest segment      : #%d (avg_speed %.3f) - target for race-line/data work"
              % (slowest[0], slowest[1]))
        print("  >> least-confident seg  : #%d (avg_conf %.3f) - collect recovery data here"
              % (least_conf[0], least_conf[2]))


def try_plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if len(rows) < 2:
        return
    t0 = rows[0]["t"]
    t = [r["t"] - t0 for r in rows]
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, [r["speed_cmd"] for r in rows], label="speed_cmd")
    ax[0].plot(t, [r.get("throttle_pred", 0) for r in rows], label="throttle_pred", alpha=0.6)
    ax[0].set_ylabel("speed"); ax[0].legend(loc="upper right")
    ax[1].plot(t, [r["steering"] for r in rows], color="tab:orange")
    ax[1].set_ylabel("steering")
    ax[2].plot(t, [r["confidence"] for r in rows], color="tab:green", label="confidence")
    ax[2].plot(t, [r["severity"] for r in rows], color="tab:red", alpha=0.6, label="severity")
    ax[2].set_ylabel("conf / sev"); ax[2].set_xlabel("time (s)"); ax[2].legend(loc="upper right")
    out = os.path.splitext(path)[0] + ".png"
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("  plot saved       : %s" % out)


def main():
    ap = argparse.ArgumentParser(description="Analyze fast-lap telemetry CSVs.")
    ap.add_argument("paths", nargs="+", help="CSV file(s) or glob(s)")
    ap.add_argument("--segments", type=int, default=10, help="number of segments to split each run into")
    args = ap.parse_args()

    files = []
    for p in args.paths:
        files.extend(sorted(glob(p)))
    if not files:
        print("No files matched.", file=sys.stderr)
        sys.exit(1)

    for path in files:
        print("\n=== %s ===" % path)
        rows = load(path)
        summarize(rows, path)
        segment_report(rows, args.segments)
        try_plot(rows, path)


if __name__ == "__main__":
    main()
