#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot training curves from train_val_metrics.csv")
    p.add_argument("--metrics-csv", type=Path, required=True, help="Path to train_val_metrics.csv")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory where plots are saved")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    csv_path = args.metrics_csv.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "epoch" not in df.columns:
        raise ValueError("CSV missing required column: epoch")

    epochs = df["epoch"].to_numpy()

    # Loss plot
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot(epochs, df["train_loss"], marker="o", label="train_loss")
    ax.plot(epochs, df["val_loss"], marker="o", label="val_loss")
    ax.set_title("Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    loss_path = out_dir / "curve_loss.png"
    fig.savefig(loss_path, dpi=150)
    plt.close(fig)

    # IoU per class plot
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot(epochs, df["train_iou_noflood"], marker="o", label="train_iou_noflood")
    ax.plot(epochs, df["train_iou_flood"], marker="o", label="train_iou_flood")
    ax.plot(epochs, df["val_iou_noflood"], marker="o", label="val_iou_noflood")
    ax.plot(epochs, df["val_iou_flood"], marker="o", label="val_iou_flood")
    ax.set_title("IoU Per Class")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("IoU")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    iou_path = out_dir / "curve_iou_per_class.png"
    fig.savefig(iou_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {loss_path}")
    print(f"Saved: {iou_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
