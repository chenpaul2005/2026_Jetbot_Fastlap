#!/usr/bin/env python3
"""Check ff_*.jpg dataset before training."""
import argparse
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fastlap_train.dataset import parse_fields  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="datasets/<name> or path to image folder")
    args = ap.parse_args()

    path = args.path
    if not os.path.isdir(path):
        path = os.path.join(ROOT, "datasets", args.path)
    if not os.path.isdir(path):
        raise SystemExit("not found: %s" % args.path)

    files = sorted(glob.glob(os.path.join(path, "*.jpg")))
    bad = []
    runs = {}
    throttles = []

    for f in files:
        base = os.path.basename(f)
        if not base.startswith("ff_"):
            bad.append((base, "not ff_ prefix"))
            continue
        try:
            x, y, t, run = parse_fields(base)
            runs[run] = runs.get(run, 0) + 1
            throttles.append(t)
        except Exception as e:
            bad.append((base, str(e)))

    print("path:", path)
    print("images:", len(files))
    print("bad:", len(bad))
    if bad[:5]:
        for b, msg in bad[:5]:
            print("  ", b, "->", msg)
    print("runs:", dict(sorted(runs.items())))
    if len(runs) < 2:
        print("WARNING: only one run_tag — training will use random split, not group split.")
        print("         Use different run_tag values per collection session.")
    if throttles:
        print("throttle min/avg/max: %.2f / %.2f / %.2f"
              % (min(throttles), sum(throttles) / len(throttles), max(throttles)))
    if len(files) < 200:
        print("WARNING: fewer than 200 images — consider collecting more variety.")

    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
