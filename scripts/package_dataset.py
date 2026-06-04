#!/usr/bin/env python3
"""Zip a datasets/<name>/ folder for transfer to Mac/Linux for training."""
import argparse
import datetime
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="dataset folder name under datasets/")
    ap.add_argument("--output-dir", default=None, help="default: exports/")
    args = ap.parse_args()

    src = os.path.join(ROOT, "datasets", args.dataset)
    if not os.path.isdir(src):
        raise SystemExit("not found: %s" % src)

    out_dir = args.output_dir or os.path.join(ROOT, "exports")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    zip_path = os.path.join(out_dir, "%s_%s.zip" % (args.dataset, stamp))

    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(src):
            for f in files:
                if f.lower().endswith(".jpg"):
                    full = os.path.join(root, f)
                    arc = os.path.join("datasets", args.dataset, os.path.relpath(full, src))
                    zf.write(full, arc)
                    n += 1

    print("wrote %s (%d images)" % (zip_path, n))
    print("On Mac/Linux:")
    print("  cd road_following_fastlap && unzip -o %s" % zip_path)


if __name__ == "__main__":
    main()
