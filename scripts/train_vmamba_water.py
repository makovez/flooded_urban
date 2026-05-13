#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib
import json
import random
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import albumentations as A
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

# Local preset module created in this repo.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from albumentations_presets import train_transforms_256, val_test_transforms_256  # noqa: E402

# Vendored VMamba module.
VMAMBA_PATH = str((Path(__file__).resolve().parents[1] / "third_party/VMamba").resolve())
if VMAMBA_PATH not in sys.path:
    sys.path.insert(0, VMAMBA_PATH)

_VMAMBA_MODULE = None


def get_vmamba_module():
    global _VMAMBA_MODULE
    if _VMAMBA_MODULE is None:
        _VMAMBA_MODULE = importlib.import_module("vmamba")
    return _VMAMBA_MODULE


@dataclass
class EpochStats:
    epoch: int
    train_loss: float
    val_loss: float
    train_iou_noflood: float
    train_iou_flood: float
    val_iou_noflood: float
    val_iou_flood: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VMamba-based water segmentation")
    parser.add_argument("--manifest", type=Path, required=True, help="Patch manifest CSV")
    parser.add_argument("--out-dir", type=Path, required=True, help="Experiment output directory")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--limit-train", type=int, default=0, help="Optional train sample cap (0=all)")
    parser.add_argument("--limit-val", type=int, default=0, help="Optional val sample cap (0=all)")
    parser.add_argument("--limit-test", type=int, default=0, help="Optional test sample cap (0=all)")
    parser.add_argument(
        "--cache-size",
        type=int,
        default=0,
        help="Max number of raw patches cached in RAM per split (0=disabled)",
    )
    parser.add_argument(
        "--persistent-workers",
        action="store_true",
        help="Keep DataLoader workers alive between epochs (requires --num-workers > 0)",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="DataLoader prefetch factor per worker (used only when --num-workers > 0)",
    )
    parser.add_argument(
        "--no-tqdm",
        action="store_true",
        help="Disable tqdm progress bars",
    )
    parser.add_argument(
        "--tqdm-leave",
        action="store_true",
        help="Keep tqdm bars on screen after each loop",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PatchManifestDataset(Dataset):
    def __init__(self, rows, transform: A.Compose | None = None, cache_size: int = 0):
        self.rows = rows.reset_index(drop=True)
        self.transform = transform
        self.cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.rows)

    def _read_patch(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        if self.cache_size > 0 and idx in self._cache:
            x_cached, y_cached = self._cache.pop(idx)
            # Move key to end to keep LRU order and return copies for safe in-place transforms.
            self._cache[idx] = (x_cached, y_cached)
            return x_cached.copy(), y_cached.copy()

        rec = self.rows.iloc[idx]
        v_path = rec["visual_path"]
        g_path = rec["gt_path"]
        row_off = int(rec["row_off"])
        col_off = int(rec["col_off"])
        patch_size = int(rec["patch_size"])
        window = rasterio.windows.Window(col_off=col_off, row_off=row_off, width=patch_size, height=patch_size)

        with rasterio.open(v_path) as ds_v:
            x = ds_v.read(window=window)
        with rasterio.open(g_path) as ds_g:
            y = ds_g.read(1, window=window)

        if self.cache_size > 0:
            if len(self._cache) >= self.cache_size:
                self._cache.popitem(last=False)
            self._cache[idx] = (x.copy(), y.copy())

        return x, y

    def __getitem__(self, idx: int):
        x, y = self._read_patch(idx)

        # Convert CHW -> HWC for albumentations.
        x = np.transpose(x, (1, 2, 0))

        # Normalization for uint-like imagery.
        if np.issubdtype(x.dtype, np.integer):
            x = x.astype(np.float32) / 255.0
        else:
            x = x.astype(np.float32)
            vmax = np.percentile(x, 99.5)
            if vmax > 0:
                x = np.clip(x / vmax, 0.0, 1.0)

        # Binary class map: 0=no water, 1=water.
        y = (y > 0).astype(np.int64)

        if self.transform is not None:
            tr = self.transform(image=x, mask=y)
            x = tr["image"]
            y = tr["mask"]

        x = np.transpose(x, (2, 0, 1))
        x_t = torch.from_numpy(x).float()
        y_t = torch.from_numpy(y).long()
        return x_t, y_t


class VMambaSegModel(nn.Module):
    """A lightweight FPN-style decoder on top of VMamba backbone features."""

    def __init__(self):
        super().__init__()
        vmamba = get_vmamba_module()
        self.backbone = vmamba.Backbone_VSSM(
            out_indices=(0, 1, 2, 3),
            dims=[32, 64, 128, 256],
            depths=[1, 1, 2, 1],
            ssm_d_state=1,
            ssm_ratio=1.0,
            forward_type="v05_noz",
            drop_path_rate=0.05,
        )

        self.lat3 = nn.Conv2d(256, 128, kernel_size=1)
        self.lat2 = nn.Conv2d(128, 128, kernel_size=1)
        self.lat1 = nn.Conv2d(64, 128, kernel_size=1)
        self.lat0 = nn.Conv2d(32, 128, kernel_size=1)

        self.smooth2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.smooth1 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.smooth0 = nn.Conv2d(128, 128, kernel_size=3, padding=1)

        self.head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0, f1, f2, f3 = self.backbone(x)

        p3 = self.lat3(f3)
        p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.smooth2(p2)
        p1 = self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.smooth1(p1)
        p0 = self.lat0(f0) + F.interpolate(p1, size=f0.shape[-2:], mode="bilinear", align_corners=False)
        p0 = self.smooth0(p0)

        logits = self.head(p0)
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_class_weights(train_rows) -> torch.Tensor:
    flood = float(train_rows["flood_pixels"].sum())
    noflood = float(train_rows["noflood_pixels"].sum())
    total = max(flood + noflood, 1.0)
    w0 = total / max(noflood, 1.0)
    w1 = total / max(flood, 1.0)
    w = torch.tensor([w0, w1], dtype=torch.float32)
    return w / w.sum() * 2.0


def iou_per_class(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    ious = []
    for cls in (0, 1):
        p = pred == cls
        t = target == cls
        inter = (p & t).sum().item()
        union = (p | t).sum().item()
        iou = inter / union if union > 0 else 0.0
        ious.append(iou)
    return float(ious[0]), float(ious[1])


def run_epoch(model, loader, criterion, optimizer, device, train: bool, desc: str, use_tqdm: bool, tqdm_leave: bool):
    model.train(train)
    total_loss = 0.0
    all_pred = []
    all_tgt = []

    iterator = tqdm(loader, desc=desc, leave=tqdm_leave, disable=not use_tqdm)
    for x, y in iterator:
        x = x.to(device)
        y = y.to(device)

        if train:
            optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = criterion(logits, y)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * x.size(0)
        running = total_loss / max(1, (len(all_pred) + 1) * x.size(0))
        if use_tqdm:
            iterator.set_postfix(loss=f"{running:.4f}")
        pred = torch.argmax(logits, dim=1)
        all_pred.append(pred.detach().cpu())
        all_tgt.append(y.detach().cpu())

    n = len(loader.dataset)
    mean_loss = total_loss / max(1, n)
    pred_cat = torch.cat(all_pred, dim=0)
    tgt_cat = torch.cat(all_tgt, dim=0)
    iou0, iou1 = iou_per_class(pred_cat, tgt_cat)
    return mean_loss, iou0, iou1


def evaluate_split(model, loader, criterion, device, desc: str, use_tqdm: bool, tqdm_leave: bool):
    model.eval()
    total_loss = 0.0
    all_pred = []
    all_tgt = []
    with torch.no_grad():
        iterator = tqdm(loader, desc=desc, leave=tqdm_leave, disable=not use_tqdm)
        for x, y in iterator:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            running = total_loss / max(1, (len(all_pred) + 1) * x.size(0))
            if use_tqdm:
                iterator.set_postfix(loss=f"{running:.4f}")
            pred = torch.argmax(logits, dim=1)
            all_pred.append(pred.detach().cpu())
            all_tgt.append(y.detach().cpu())

    n = len(loader.dataset)
    mean_loss = total_loss / max(1, n)
    pred_cat = torch.cat(all_pred, dim=0)
    tgt_cat = torch.cat(all_tgt, dim=0)
    iou0, iou1 = iou_per_class(pred_cat, tgt_cat)
    return mean_loss, iou0, iou1


def save_epoch_csv(path: Path, rows: list[EpochStats]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "train_iou_noflood",
            "train_iou_flood",
            "val_iou_noflood",
            "val_iou_flood",
        ])
        for r in rows:
            w.writerow([
                r.epoch,
                r.train_loss,
                r.val_loss,
                r.train_iou_noflood,
                r.train_iou_flood,
                r.val_iou_noflood,
                r.val_iou_flood,
            ])


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = args.manifest.resolve()
    import pandas as pd

    df = pd.read_csv(manifest)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    if args.limit_train > 0:
        train_df = train_df.sample(n=min(args.limit_train, len(train_df)), random_state=args.seed)
    if args.limit_val > 0:
        val_df = val_df.sample(n=min(args.limit_val, len(val_df)), random_state=args.seed)
    if args.limit_test > 0:
        test_df = test_df.sample(n=min(args.limit_test, len(test_df)), random_state=args.seed)

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise RuntimeError("Train/val/test splits must be non-empty")

    train_ds = PatchManifestDataset(train_df, transform=train_transforms_256(), cache_size=args.cache_size)
    val_ds = PatchManifestDataset(val_df, transform=val_test_transforms_256(), cache_size=args.cache_size)
    test_ds = PatchManifestDataset(test_df, transform=val_test_transforms_256(), cache_size=args.cache_size)

    dl_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": False,
    }
    if args.num_workers > 0:
        dl_kwargs["persistent_workers"] = args.persistent_workers
        dl_kwargs["prefetch_factor"] = max(1, args.prefetch_factor)

    train_loader = DataLoader(train_ds, shuffle=True, **dl_kwargs)

    eval_dl_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": 0,
        "pin_memory": False,
    }
    val_loader = DataLoader(val_ds, shuffle=False, **eval_dl_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **eval_dl_kwargs)

    device = pick_device()
    model = VMambaSegModel().to(device)

    class_weights = compute_class_weights(train_df).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    history: list[EpochStats] = []
    best_val_iou = -1.0
    best_path = out_dir / "best_model.pt"
    use_tqdm = not args.no_tqdm
    tqdm_leave = args.tqdm_leave

    for epoch in range(1, args.epochs + 1):
        train_loss, train_iou0, train_iou1 = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            train=True,
            desc=f"train e{epoch}/{args.epochs}",
            use_tqdm=use_tqdm,
            tqdm_leave=tqdm_leave,
        )
        val_loss, val_iou0, val_iou1 = evaluate_split(
            model,
            val_loader,
            criterion,
            device,
            desc=f"val e{epoch}/{args.epochs}",
            use_tqdm=use_tqdm,
            tqdm_leave=tqdm_leave,
        )

        s = EpochStats(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            train_iou_noflood=train_iou0,
            train_iou_flood=train_iou1,
            val_iou_noflood=val_iou0,
            val_iou_flood=val_iou1,
        )
        history.append(s)

        mean_val_iou = (val_iou0 + val_iou1) / 2.0
        if mean_val_iou > best_val_iou:
            best_val_iou = mean_val_iou
            torch.save(model.state_dict(), best_path)

        print(
            f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_iou_no={train_iou0:.4f} train_iou_w={train_iou1:.4f} "
            f"val_iou_no={val_iou0:.4f} val_iou_w={val_iou1:.4f}"
        )

    # Test with best model.
    model.load_state_dict(torch.load(best_path, map_location=device))
    test_loss, test_iou0, test_iou1 = evaluate_split(
        model,
        test_loader,
        criterion,
        device,
        desc="test",
        use_tqdm=use_tqdm,
        tqdm_leave=tqdm_leave,
    )

    save_epoch_csv(out_dir / "train_val_metrics.csv", history)

    summary = {
        "manifest": str(manifest),
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "cache_size": args.cache_size,
        "persistent_workers": bool(args.persistent_workers),
        "prefetch_factor": int(max(1, args.prefetch_factor)),
        "num_train": int(len(train_df)),
        "num_val": int(len(val_df)),
        "num_test": int(len(test_df)),
        "class_weights": [float(class_weights[0].item()), float(class_weights[1].item())],
        "best_val_mean_iou": float(best_val_iou),
        "test_loss": float(test_loss),
        "test_iou_noflood": float(test_iou0),
        "test_iou_flood": float(test_iou1),
    }
    with (out_dir / "test_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"test_loss={test_loss:.4f} test_iou_no={test_iou0:.4f} "
        f"test_iou_w={test_iou1:.4f} best_val_mean_iou={best_val_iou:.4f}"
    )
    print(f"saved: {out_dir / 'train_val_metrics.csv'}")
    print(f"saved: {out_dir / 'test_summary.json'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
