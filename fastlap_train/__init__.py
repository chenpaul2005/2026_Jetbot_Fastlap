"""Fast-lap training utilities (Jetson, Mac M1/MPS, Linux CUDA/CPU)."""

from .dataset import XYTDataset, parse_fields
from .train import run_training, pick_device

__all__ = ["XYTDataset", "parse_fields", "run_training", "pick_device"]
