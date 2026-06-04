#!/usr/bin/env python3
"""A/B compare two groups of fast-lap telemetry runs (e.g. baseline vs candidate).

Each "run" is one telemetry CSV produced by live_demo_fastlap.ipynb. Group several
repeat runs per config and compare medians (more robust than a single best lap).

Usage:
    # compare a baseline config against a candidate config (3 repeats each)
    python3 ab_compare.py --a "telemetry/run_baseline_*.csv" --b "telemetry/run_fast_*.csv"

    # name the groups for nicer output
    python3 ab_compare.py --a "telemetry/run_safe_*.csv"  --a-name safe \
                          --b "telemetry/run_aggr_*.csv" --b-name aggressive

What it reports per group:
    runs, median duration (s), median avg speed, median avg confidence,
    and a "speed*time" distance proxy. Lower duration at equal/again-higher
    distance proxy = faster. Confidence dropping a lot = you are trading away
    stability and should watch crash rate.

NOTE: actual lap time and crashes/offs are best recorded by hand in
results_log.md - telemetry duration only covers the time the loop was attached.
"""
import argparse
import csv
import statistics
from glob import glob


def load(path):
    rows = []
    with open(path, "r") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({k: (float(v) if k != "lap" else v) for k, v in r.items()})
            except (ValueError, TypeError):
                continue
    return rows


def run_metrics(rows):
    if len(rows) < 2:
        return None
    t = [r["t"] for r in rows]
    duration = max(t) - min(t)
    avg_speed = sum(r["speed_cmd"] for r in rows) / len(rows)
    avg_conf = sum(r["confidence"] for r in rows) / len(rows)
    dist = 0.0
    for i in range(1, len(rows)):
        dt = rows[i]["t"] - rows[i - 1]["t"]
        if 0 < dt < 1.0:
            dist += rows[i]["speed_cmd"] * dt
    return {"duration": duration, "avg_speed": avg_speed, "avg_conf": avg_conf, "dist": dist}


def group_metrics(paths):
    metrics = [m for m in (run_metrics(load(p)) for p in paths) if m]
    if not metrics:
        return None

    def med(key):
        return statistics.median(m[key] for m in metrics)

    return {
        "runs": len(metrics),
        "duration": med("duration"),
        "avg_speed": med("avg_speed"),
        "avg_conf": med("avg_conf"),
        "dist": med("dist"),
    }


def show(name, g):
    if not g:
        print("  group %s: no usable runs" % name)
        return
    print("  %-12s runs=%d  median duration=%.2fs  avg_speed=%.3f  avg_conf=%.3f  dist=%.2f"
          % (name, g["runs"], g["duration"], g["avg_speed"], g["avg_conf"], g["dist"]))


def main():
    ap = argparse.ArgumentParser(description="A/B compare telemetry run groups.")
    ap.add_argument("--a", required=True, help="glob for group A runs")
    ap.add_argument("--b", required=True, help="glob for group B runs")
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    args = ap.parse_args()

    ga = group_metrics(sorted(glob(args.a)))
    gb = group_metrics(sorted(glob(args.b)))

    print("\n=== A/B comparison ===")
    show(args.a_name, ga)
    show(args.b_name, gb)

    if ga and gb:
        d = gb["duration"] - ga["duration"]
        faster = args.b_name if d < 0 else args.a_name
        print("\n  duration delta (%s - %s): %+.2fs  -> %s is faster"
              % (args.b_name, args.a_name, d, faster))
        conf_drop = ga["avg_conf"] - gb["avg_conf"]
        if conf_drop > 0.1:
            print("  caution: %s avg confidence is %.2f lower - verify crash rate in results_log.md"
                  % (args.b_name, conf_drop))


if __name__ == "__main__":
    main()
