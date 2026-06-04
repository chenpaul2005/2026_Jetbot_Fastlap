"""Train ResNet18 (x, y, throttle) — optimized for Mac/Linux; runs on Jetson too."""

import datetime
import json
import os
import platform

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models

from .dataset import XYTDataset


def pick_device(requested="auto"):
    """auto: cuda -> mps (Apple) -> cpu."""
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def is_jetson():
    try:
        with open("/etc/nv_tegra_release", "r"):
            return True
    except OSError:
        return False


def build_resnet18(num_outputs=3):
    try:
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
    except (AttributeError, TypeError):
        model = models.resnet18(pretrained=True)
    model.fc = torch.nn.Linear(512, num_outputs)
    return model


def make_loaders(dataset, test_percent=0.1, batch_size=16, num_workers=4, seed=42):
    runs = dataset.runs()
    unique_runs = sorted(set(runs))

    if len(unique_runs) >= 2:
        rng = np.random.RandomState(seed)
        shuffled = list(unique_runs)
        rng.shuffle(shuffled)
        n_test_target = max(1, int(round(test_percent * len(dataset))))
        test_runs, n_held = set(), 0
        for r in shuffled:
            if n_held >= n_test_target and len(test_runs) >= 1:
                break
            test_runs.add(r)
            n_held += runs.count(r)
        test_idx = [i for i, r in enumerate(runs) if r in test_runs]
        train_idx = [i for i, r in enumerate(runs) if r not in test_runs]
        train_dataset = torch.utils.data.Subset(dataset, train_idx)
        test_dataset = torch.utils.data.Subset(dataset, test_idx)
        split_info = {"type": "group_by_run", "test_runs": sorted(test_runs)}
    else:
        num_test = max(1, int(test_percent * len(dataset)))
        train_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [len(dataset) - num_test, num_test]
        )
        split_info = {"type": "random", "test_runs": []}

    # MPS/CPU on macOS: high num_workers can hang; cap workers on non-CUDA
    device_kind = "cuda" if torch.cuda.is_available() else "other"
    if device_kind != "cuda" and num_workers > 0:
        num_workers = min(num_workers, 4)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader, split_info


def split_loss(outputs, labels):
    steer = F.mse_loss(outputs[:, 0:2], labels[:, 0:2])
    thr = F.mse_loss(outputs[:, 2], labels[:, 2])
    return steer, thr


def run_training(
    dataset_dir,
    model_path,
    epochs=30,
    throttle_weight=0.3,
    test_percent=0.1,
    batch_size=16,
    num_workers=4,
    device="auto",
    use_half=False,
):
    """
    Train and save state_dict + .meta.json next to model_path.

    use_half: only applied on CUDA (Jetson/Linux GPU). MPS/CPU stay float32.
    """
    dataset = XYTDataset(dataset_dir, random_hflips=False)
    train_loader, test_loader, split_info = make_loaders(
        dataset, test_percent=test_percent, batch_size=batch_size, num_workers=num_workers
    )

    dev = pick_device(device)
    model = build_resnet18(3).to(dev)

    half = bool(use_half and dev.type == "cuda")
    if half:
        model = model.half()

    optimizer = optim.Adam(model.parameters())
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    best_steer_loss = 1e9
    last_te_thr = None

    for epoch in range(epochs):
        model.train()
        tr_steer = tr_thr = 0.0
        for images, labels in train_loader:
            images = images.to(dev)
            labels = labels.to(dev)
            if half:
                images = images.half()
            optimizer.zero_grad()
            outputs = model(images)
            steer, thr = split_loss(outputs, labels)
            loss = steer + throttle_weight * thr
            loss.backward()
            optimizer.step()
            tr_steer += float(steer)
            tr_thr += float(thr)
        tr_steer /= len(train_loader)
        tr_thr /= len(train_loader)

        model.eval()
        te_steer = te_thr = 0.0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(dev)
                labels = labels.to(dev)
                if half:
                    images = images.half()
                outputs = model(images)
                steer, thr = split_loss(outputs, labels)
                te_steer += float(steer)
                te_thr += float(thr)
        te_steer /= len(test_loader)
        te_thr /= len(test_loader)
        last_te_thr = te_thr

        print(
            "epoch %2d | train steer %.4f thr %.4f | test steer %.4f thr %.4f"
            % (epoch, tr_steer, tr_thr, te_steer, te_thr)
        )

        if te_steer < best_steer_loss:
            best_steer_loss = te_steer
            # Always save float weights for Jetson live demo (.half() at load time)
            torch.save(model.state_dict(), model_path)
            meta = {
                "model_file": os.path.basename(model_path),
                "dataset_dir": dataset_dir,
                "dataset_size": len(dataset),
                "epoch_saved": epoch,
                "best_test_steer_mse": round(best_steer_loss, 6),
                "test_throttle_mse": round(te_thr, 6),
                "throttle_weight": throttle_weight,
                "outputs": ["x", "y", "throttle"],
                "split": split_info,
                "device_trained": str(dev),
                "host": platform.node(),
                "platform": platform.platform(),
                "saved_at": datetime.datetime.now().isoformat(),
            }
            meta_path = model_path.replace(".pth", ".meta.json")
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

    result = {
        "model_path": model_path,
        "best_test_steer_mse": best_steer_loss,
        "test_throttle_mse": last_te_thr,
        "device": str(dev),
        "train_size": len(train_loader.dataset),
        "test_size": len(test_loader.dataset),
    }
    print("Done.", result)
    return result
