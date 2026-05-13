#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


@dataclass(frozen=True)
class RatioSpec:
    noflood: int
    flood: int

    @property
    def label(self) -> str:
        return f"{self.noflood}_{self.flood}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build 256x256 patch-level manifests from tile-level split manifest and "
            "create balanced train manifests with configurable noflood:flood ratios."
        )
    )
    parser.add_argument(
        "--input-manifest",
        type=Path,
        default=Path("data/dataset_1024_split/split_manifest.csv"),
        help="Tile-level split manifest with columns split, scene, visual_path, gt_path",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/dataset_1024_split/patches_256"),
        help="Output folder for full and ratio-based manifests",
    )
    parser.add_argument("--patch-size", type=int, default=256, help="Patch size in pixels")
    parser.add_argument("--stride", type=int, default=256, help="Patch stride in pixels")
    parser.add_argument(
        "--flood-threshold",
        type=float,
        default=0.01,
        help="Patch is flood-positive if flood_ratio >= threshold",
    )
    parser.add_argument(
        "--min-valid-pixels",
        type=int,
        default=16,
        help="Minimum count of valid pixels required for a patch to be kept",
    )
    parser.add_argument(
        "--exclude-nodata",
        action="store_true",
        help="Exclude nodata pixels from patch statistics (default includes them as noflood)",
    )
    parser.add_argument(
        "--min-flood-pixels",
        type=int,
        default=1,
        help="Minimum flood pixels required to mark a patch as flood-positive",
    )
    parser.add_argument(
        "--ratios",
        type=str,
        default="1:1,1:2,1:3",
        help="Comma-separated noflood:flood ratios, e.g. 1:1,1:2,1:3",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument(
        "--max-tiles",
        type=int,
        default=0,
        help="Optional cap on number of input tiles to process (0 = all)",
    )
    parser.add_argument(
        "--strict-ratio",
        action="store_true",
        help="Fail if any requested ratio cannot be satisfied",
    )
    return parser.parse_args()


def parse_ratio_specs(text: str) -> list[RatioSpec]:
    specs: list[RatioSpec] = []
    for raw in text.split(","):
        token = raw.strip()
        if not token:
            continue
        parts = token.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid ratio token: {token}")
        noflood, flood = int(parts[0]), int(parts[1])
        if noflood <= 0 or flood <= 0:
            raise ValueError(f"Ratio values must be > 0: {token}")
        specs.append(RatioSpec(noflood=noflood, flood=flood))
    if not specs:
        raise ValueError("No valid ratios were provided")
    return specs


def iter_windows(width: int, height: int, patch_size: int, stride: int) -> Iterable[Window]:
    max_row = height - patch_size + 1
    max_col = width - patch_size + 1
    if max_row <= 0 or max_col <= 0:
        return

    for row_off in range(0, max_row, stride):
        for col_off in range(0, max_col, stride):
            yield Window(col_off=col_off, row_off=row_off, width=patch_size, height=patch_size)


def to_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else p.resolve()


def patch_stats(
    gt_ds: rasterio.io.DatasetReader,
    window: Window,
    min_valid_pixels: int,
    exclude_nodata: bool,
) -> tuple[int, int, int, float] | None:
    data = gt_ds.read(1, window=window)

    nodata = gt_ds.nodata
    if exclude_nodata and nodata is not None:
        valid = data != nodata
    else:
        valid = np.ones_like(data, dtype=bool)

    valid_pixels = int(valid.sum())
    if valid_pixels < min_valid_pixels:
        return None

    flood_pixels = int(((data > 0) & valid).sum())
    nonflood_pixels = int(((data <= 0) & valid).sum())
    flood_ratio = float(flood_pixels / valid_pixels) if valid_pixels > 0 else 0.0
    return valid_pixels, flood_pixels, nonflood_pixels, flood_ratio


def build_full_manifest(
    tile_manifest: pd.DataFrame,
    patch_size: int,
    stride: int,
    min_valid_pixels: int,
    min_flood_pixels: int,
    flood_threshold: float,
    max_tiles: int,
    exclude_nodata: bool,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    required_cols = {"split", "scene", "tile_name", "visual_path", "gt_path"}
    missing = sorted(required_cols - set(tile_manifest.columns))
    if missing:
        raise ValueError(f"Input manifest missing required columns: {missing}")

    if max_tiles > 0:
        sampled_parts = []
        for split_name, split_df in tile_manifest.groupby("split", sort=False):
            sampled_parts.append(split_df.head(max_tiles))
            print(
                f"INFO max-tiles applied for split={split_name}: "
                f"{len(split_df.head(max_tiles))} / {len(split_df)}"
            )
        tile_manifest = pd.concat(sampled_parts, ignore_index=True)

    for idx, rec in tile_manifest.iterrows():
        split = str(rec["split"])
        scene = str(rec["scene"])
        tile_name = str(rec["tile_name"])
        visual_path = to_path(rec["visual_path"])
        gt_path = to_path(rec["gt_path"])

        if not gt_path.exists():
            print(f"WARN missing GT for tile index {idx}: {gt_path}")
            continue
        if not visual_path.exists():
            print(f"WARN missing visual for tile index {idx}: {visual_path}")
            continue

        with rasterio.open(gt_path) as gt_ds:
            width, height = gt_ds.width, gt_ds.height

            if width < patch_size or height < patch_size:
                print(f"WARN tile too small for patch size {patch_size}: {gt_path}")
                continue

            tile_stem = Path(tile_name).stem
            patch_idx = 0
            for window in iter_windows(width=width, height=height, patch_size=patch_size, stride=stride):
                stats = patch_stats(
                    gt_ds,
                    window,
                    min_valid_pixels=min_valid_pixels,
                    exclude_nodata=exclude_nodata,
                )
                if stats is None:
                    continue

                valid_pixels, flood_pixels, nonflood_pixels, flood_ratio = stats
                is_flood_patch = int(
                    flood_pixels >= min_flood_pixels and flood_ratio >= flood_threshold
                )

                row_off = int(window.row_off)
                col_off = int(window.col_off)
                patch_id = f"{tile_stem}__r{row_off}_c{col_off}"
                rows.append(
                    {
                        "split": split,
                        "scene": scene,
                        "tile_name": tile_name,
                        "patch_id": patch_id,
                        "patch_index_in_tile": patch_idx,
                        "visual_path": str(visual_path),
                        "gt_path": str(gt_path),
                        "row_off": row_off,
                        "col_off": col_off,
                        "patch_size": patch_size,
                        "stride": stride,
                        "valid_pixels": valid_pixels,
                        "flood_pixels": flood_pixels,
                        "noflood_pixels": nonflood_pixels,
                        "flood_ratio": flood_ratio,
                        "is_flood_patch": is_flood_patch,
                    }
                )
                patch_idx += 1

    if not rows:
        raise RuntimeError("No patches generated. Check paths, patch size, and mask values.")

    return pd.DataFrame(rows)


def sample_train_with_ratio(
    train_df: pd.DataFrame,
    ratio: RatioSpec,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    flood_df = train_df[train_df["is_flood_patch"] == 1]
    noflood_df = train_df[train_df["is_flood_patch"] == 0]

    max_units_noflood = len(noflood_df) // ratio.noflood
    max_units_flood = len(flood_df) // ratio.flood
    units = min(max_units_noflood, max_units_flood)

    if units <= 0:
        raise RuntimeError(
            f"Not enough patches to satisfy ratio {ratio.noflood}:{ratio.flood}. "
            f"noflood={len(noflood_df)} flood={len(flood_df)}"
        )

    n_noflood = units * ratio.noflood
    n_flood = units * ratio.flood

    ratio_seed = seed + ratio.noflood * 1000 + ratio.flood
    sampled_noflood = noflood_df.sample(n=n_noflood, random_state=ratio_seed, replace=False)
    sampled_flood = flood_df.sample(n=n_flood, random_state=ratio_seed + 1, replace=False)

    sampled = pd.concat([sampled_noflood, sampled_flood], ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=ratio_seed + 2).reset_index(drop=True)

    observed = n_noflood / max(1, n_flood)
    summary = {
        "ratio_name": f"{ratio.noflood}:{ratio.flood}",
        "selected_train_patches": int(len(sampled)),
        "selected_noflood": int(n_noflood),
        "selected_flood": int(n_flood),
        "observed_noflood_to_flood": float(observed),
        "available_noflood": int(len(noflood_df)),
        "available_flood": int(len(flood_df)),
    }
    return sampled, summary


def main() -> int:
    args = parse_args()
    ratio_specs = parse_ratio_specs(args.ratios)

    input_manifest = args.input_manifest.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_manifest.exists():
        raise FileNotFoundError(f"Input manifest not found: {input_manifest}")

    tile_manifest = pd.read_csv(input_manifest)
    full_df = build_full_manifest(
        tile_manifest=tile_manifest,
        patch_size=args.patch_size,
        stride=args.stride,
        min_valid_pixels=args.min_valid_pixels,
        min_flood_pixels=args.min_flood_pixels,
        flood_threshold=args.flood_threshold,
        max_tiles=args.max_tiles,
        exclude_nodata=args.exclude_nodata,
    )

    full_manifest_path = output_dir / "patch_manifest_all.csv"
    full_df.to_csv(full_manifest_path, index=False)

    val_test_df = full_df[full_df["split"] != "train"].copy()
    train_df = full_df[full_df["split"] == "train"].copy()

    summaries: dict[str, object] = {
        "input_manifest": str(input_manifest),
        "output_dir": str(output_dir),
        "patch_size": int(args.patch_size),
        "stride": int(args.stride),
        "flood_threshold": float(args.flood_threshold),
        "min_valid_pixels": int(args.min_valid_pixels),
        "min_flood_pixels": int(args.min_flood_pixels),
        "exclude_nodata": bool(args.exclude_nodata),
        "seed": int(args.seed),
        "max_tiles": int(args.max_tiles),
        "full_manifest_rows": int(len(full_df)),
        "train_rows": int(len(train_df)),
        "val_test_rows": int(len(val_test_df)),
        "ratios": [],
    }

    for ratio in ratio_specs:
        try:
            sampled_train_df, ratio_summary = sample_train_with_ratio(
                train_df=train_df,
                ratio=ratio,
                seed=args.seed,
            )
        except RuntimeError as exc:
            if args.strict_ratio:
                raise
            msg = str(exc)
            print(f"WARN ratio skipped: {msg}")
            summaries["ratios"].append(
                {
                    "ratio_name": f"{ratio.noflood}:{ratio.flood}",
                    "status": "skipped",
                    "reason": msg,
                }
            )
            continue

        ratio_train_path = output_dir / f"patch_manifest_train_ratio_{ratio.label}.csv"
        ratio_full_path = output_dir / f"patch_manifest_ratio_{ratio.label}.csv"

        sampled_train_df.to_csv(ratio_train_path, index=False)

        ratio_full_df = pd.concat([sampled_train_df, val_test_df], ignore_index=True)
        ratio_full_df.to_csv(ratio_full_path, index=False)

        summaries["ratios"].append(
            {
                **ratio_summary,
                "status": "ok",
                "train_manifest": str(ratio_train_path),
                "full_manifest": str(ratio_full_path),
            }
        )

    summary_path = output_dir / "patch_manifest_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    print(f"Input manifest: {input_manifest}")
    print(f"Output dir: {output_dir}")
    print(f"Full patch manifest: {full_manifest_path}")
    print(f"Summary: {summary_path}")
    print(f"Total patches: {len(full_df)}")

    for item in summaries["ratios"]:
        if item.get("status") != "ok":
            print(f"Ratio {item['ratio_name']} skipped: {item['reason']}")
            continue
        print(
            "Ratio "
            f"{item['ratio_name']} -> selected train patches {item['selected_train_patches']} "
            f"(noflood={item['selected_noflood']}, flood={item['selected_flood']})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
