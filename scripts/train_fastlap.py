#!/usr/bin/env python3
"""
Train fast-lap model on Mac (MPS), Linux (CUDA), or CPU.

Run from road_following_fastlap/ (this folder must contain datasets/ and models/).

Examples:
  # MacBook M1 (auto picks MPS)
  python3 scripts/train_fastlap.py --dataset ff_track1 --model aggressive_fastlap.pth

  # Linux PC with NVIDIA GPU
  python3 scripts/train_fastlap.py --dataset ff_track1 --epochs 40 --batch-size 32

  # After copying dataset zip from Jetson:
  unzip exports/ff_track1_*.zip -d datasets/
  python3 scripts/validate_dataset.py datasets/ff_track1
  python3 scripts/train_fastlap.py --dataset ff_track1
"""
import argparse
import os
import sys

# Allow importing fastlap_train from repo root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastlap_train.train import is_jetson, pick_device, run_training  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Train fast-lap (x,y,throttle) model.")
    ap.add_argument("--dataset", required=True, help="folder name under datasets/")
    ap.add_argument("--model", default="aggressive_fastlap.pth", help="output filename in models/")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--throttle-weight", type=float, default=0.3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=-1, help="-1 = auto (0 on CPU/MPS, 4 on CUDA)")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--test-percent", type=float, default=0.1)
    ap.add_argument("--half", action="store_true", help="FP16 training (CUDA only)")
    args = ap.parse_args()

    dataset_dir = os.path.join(ROOT, "datasets", args.dataset)
    model_path = os.path.join(ROOT, "models", args.model)

    if not os.path.isdir(dataset_dir):
        print("Dataset not found:", dataset_dir, file=sys.stderr)
        print("Copy or unzip your dataset into datasets/<name>/ first.", file=sys.stderr)
        sys.exit(1)

    dev = pick_device(args.device)
    num_workers = args.num_workers
    if num_workers < 0:
        num_workers = 4 if dev.type == "cuda" else 0

    if is_jetson() and dev.type == "cuda":
        print("Jetson detected — training on-device. For faster iteration, zip the")
        print("dataset and run this same script on your Mac or Linux PC instead.")

    print("device:", dev, "| workers:", num_workers, "| dataset:", dataset_dir)
    run_training(
        dataset_dir=dataset_dir,
        model_path=model_path,
        epochs=args.epochs,
        throttle_weight=args.throttle_weight,
        test_percent=args.test_percent,
        batch_size=args.batch_size,
        num_workers=num_workers,
        device=args.device,
        use_half=args.half,
    )


if __name__ == "__main__":
    main()
