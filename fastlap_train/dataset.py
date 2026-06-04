"""Dataset loader for ff_<X>_<Y>_<T>_<META>_<RUN>_<uuid>.jpg labels."""

import glob
import os

import numpy as np
import PIL.Image
import torch
import torchvision.transforms as transforms


def parse_fields(basename):
    """Return (x, y, throttle, run) from an ff_*.jpg filename."""
    stem = os.path.splitext(basename)[0]
    parts = stem.split("_")
    if len(parts) < 6 or parts[0] != "ff":
        raise ValueError("bad filename: %s" % basename)
    x_val, y_val, t_val = int(parts[1]), int(parts[2]), int(parts[3])
    run = parts[5]
    x = (x_val - 50.0) / 50.0
    y = (y_val - 50.0) / 50.0
    throttle = t_val / 100.0
    return x, y, throttle, run


class XYTDataset(torch.utils.data.Dataset):
    def __init__(self, directory, random_hflips=False):
        self.directory = directory
        self.random_hflips = random_hflips
        self.image_paths = sorted(glob.glob(os.path.join(directory, "*.jpg")))
        if not self.image_paths:
            raise FileNotFoundError("no .jpg files in %s" % directory)
        self.color_jitter = transforms.ColorJitter(0.3, 0.3, 0.3, 0.3)

    def __len__(self):
        return len(self.image_paths)

    def runs(self):
        return [parse_fields(os.path.basename(p))[3] for p in self.image_paths]

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        x, y, throttle, _ = parse_fields(os.path.basename(image_path))

        image = PIL.Image.open(image_path)
        if self.random_hflips and float(np.random.rand(1)) > 0.5:
            image = transforms.functional.hflip(image)
            x = -x
        image = self.color_jitter(image)
        image = transforms.functional.resize(image, (224, 224))
        image = transforms.functional.to_tensor(image)
        # BGR channel order to match JetBot CSI camera at inference
        image = image.numpy()[::-1].copy()
        image = torch.from_numpy(image)
        image = transforms.functional.normalize(
            image, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        )
        return image, torch.tensor([x, y, throttle]).float()
