#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch

from train_vmamba_water import VMambaSegModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export random prediction examples from test split: "
            "N flooded patches and N non-flooded patches."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/dataset_1024_split/patches_256_runs/patch_manifest_ratio_1_1.csv"),
        help="Patch manifest with split and is_flood_patch columns",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/vmamba_water/ratio_1_1/best_model.pt"),
        help="Trained model checkpoint",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/vmamba_water/ratio_1_1/examples_test"),
        help="Output directory for png examples",
    )
    parser.add_argument(
        "--num-flood",
        type=int,
        default=20,
        help="Number of flooded examples to export",
    )
    parser.add_argument(
        "--num-noflood",
        type=int,
        default=20,
        help="Number of non-flooded examples to export",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_patch(rec: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    v_path = Path(rec["visual_path"])
    g_path = Path(rec["gt_path"])
    row_off = int(rec["row_off"])
    col_off = int(rec["col_off"])
    patch_size = int(rec["patch_size"])

    window = rasterio.windows.Window(
        col_off=col_off,
        row_off=row_off,
        width=patch_size,
        height=patch_size,
    )

    with rasterio.open(v_path) as ds_v:
        x = ds_v.read(window=window)
    with rasterio.open(g_path) as ds_g:
        y = ds_g.read(1, window=window)

    # CHW -> HWC
    x = np.transpose(x, (1, 2, 0)).astype(np.float32)
    if np.issubdtype(x.dtype, np.integer):
        x = x / 255.0
    else:
        vmax = np.percentile(x, 99.5)
        if vmax > 0:
            x = np.clip(x / vmax, 0.0, 1.0)

    y = (y > 0).astype(np.uint8)
    return x, y


def to_tensor_image(x_hwc: np.ndarray) -> torch.Tensor:
    x_chw = np.transpose(x_hwc, (2, 0, 1))
    return torch.from_numpy(x_chw).float().unsqueeze(0)


def pick_rgb(x_hwc: np.ndarray) -> np.ndarray:
    if x_hwc.shape[2] >= 3:
        rgb = x_hwc[:, :, :3]
    else:
        ch = x_hwc[:, :, 0]
        rgb = np.stack([ch, ch, ch], axis=2)
    return np.clip(rgb, 0.0, 1.0)


def overlay_pred(rgb: np.ndarray, pred: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    out = rgb.copy()
    red = np.zeros_like(out)
    red[:, :, 0] = 1.0
    mask = pred.astype(bool)
    out[mask] = (1.0 - alpha) * out[mask] + alpha * red[mask]
    return np.clip(out, 0.0, 1.0)


def save_example(
    out_path: Path,
    rgb: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    title: str,
) -> None:
    fig, ax = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True)
    ax[0].imshow(rgb)
    ax[0].set_title("Input")
    ax[1].imshow(gt, cmap="Blues", vmin=0, vmax=1)
    ax[1].set_title("GT")
    ax[2].imshow(pred, cmap="Reds", vmin=0, vmax=1)
    ax[2].set_title("Prediction")
    ax[3].imshow(overlay_pred(rgb, pred))
    ax[3].set_title("Overlay (pred in red)")
    for a in ax:
        a.axis("off")
    fig.suptitle(title)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> int:
    args = parse_args()

    manifest = args.manifest.resolve()
    checkpoint = args.checkpoint.resolve()
    out_dir = args.out_dir.resolve()
    flood_dir = out_dir / "flooded"
    noflood_dir = out_dir / "non_flooded"
    flood_dir.mkdir(parents=True, exist_ok=True)
    noflood_dir.mkdir(parents=True, exist_ok=True)

    if not manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    df = pd.read_csv(manifest)
    needed = {"split", "is_flood_patch", "patch_id", "row_off", "col_off", "patch_size", "visual_path", "gt_path"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    test_df = df[df["split"] == "test"].copy()
    flood_df = test_df[test_df["is_flood_patch"] == 1]
    noflood_df = test_df[test_df["is_flood_patch"] == 0]

    n_flood = min(args.num_flood, len(flood_df))
    n_noflood = min(args.num_noflood, len(noflood_df))

    if n_flood == 0 or n_noflood == 0:
        raise RuntimeError(
            f"Not enough test examples: flooded={len(flood_df)}, non_flooded={len(noflood_df)}"
        )

    flood_samples = flood_df.sample(n=n_flood, random_state=args.seed).reset_index(drop=True)
    noflood_samples = noflood_df.sample(n=n_noflood, random_state=args.seed + 1).reset_index(drop=True)

    device = pick_device()
    model = VMambaSegModel().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    with torch.no_grad():
        for i, rec in flood_samples.iterrows():
            x_hwc, gt = load_patch(rec)
            x = to_tensor_image(x_hwc).to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

            rgb = pick_rgb(x_hwc)
            title = f"Flooded #{i+1} | patch={rec['patch_id']}"
            out_path = flood_dir / f"flooded_{i+1:02d}.png"
            save_example(out_path, rgb, gt, pred, title)

        for i, rec in noflood_samples.iterrows():
            x_hwc, gt = load_patch(rec)
            x = to_tensor_image(x_hwc).to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

            rgb = pick_rgb(x_hwc)
            title = f"NonFlooded #{i+1} | patch={rec['patch_id']}"
            out_path = noflood_dir / f"non_flooded_{i+1:02d}.png"
            save_example(out_path, rgb, gt, pred, title)

    summary = {
        "manifest": str(manifest),
        "checkpoint": str(checkpoint),
        "device": str(device),
        "requested_flood": int(args.num_flood),
        "requested_non_flood": int(args.num_noflood),
        "exported_flood": int(n_flood),
        "exported_non_flood": int(n_noflood),
        "out_dir": str(out_dir),
    }

    (out_dir / "examples_summary.json").write_text(
        json_dumps(summary),
        encoding="utf-8",
    )

    print(f"Exported flooded examples: {n_flood}")
    print(f"Exported non-flooded examples: {n_noflood}")
    print(f"Output dir: {out_dir}")
    return 0


def json_dumps(data: dict) -> str:
    import json

    return json.dumps(data, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
