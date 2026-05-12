#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create aligned square tiles from a VISUAL raster and a GT/NDWI raster. "
            "GT is reprojected/resampled on the VISUAL grid so both outputs are pixel-aligned."
        )
    )
    parser.add_argument("--visual", type=Path, required=True, help="Path to visual TIFF")
    parser.add_argument("--gt", type=Path, required=True, help="Path to GT/NDWI TIFF")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output folder for tiles")
    parser.add_argument("--tile-size", type=int, default=128, help="Tile size in pixels")
    parser.add_argument("--stride", type=int, default=128, help="Stride in pixels")
    parser.add_argument(
        "--keep-remainder",
        action="store_true",
        help="Also export border tiles smaller than tile size",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete output directory if it already exists",
    )
    return parser.parse_args()


def ensure_output_dirs(output_dir: Path, overwrite: bool) -> tuple[Path, Path]:
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)

    out_visual = output_dir / "visual"
    out_gt = output_dir / "gt"
    out_visual.mkdir(parents=True, exist_ok=True)
    out_gt.mkdir(parents=True, exist_ok=True)
    return out_visual, out_gt


def iter_windows(width: int, height: int, tile_size: int, stride: int, keep_remainder: bool):
    max_row = height if keep_remainder else (height - tile_size + 1)
    max_col = width if keep_remainder else (width - tile_size + 1)

    for row_off in range(0, max(0, max_row), stride):
        for col_off in range(0, max(0, max_col), stride):
            w = tile_size if not keep_remainder else min(tile_size, width - col_off)
            h = tile_size if not keep_remainder else min(tile_size, height - row_off)
            if w <= 0 or h <= 0:
                continue
            if not keep_remainder and (w != tile_size or h != tile_size):
                continue
            yield Window(col_off=col_off, row_off=row_off, width=w, height=h)


def main() -> None:
    args = parse_args()

    visual_path = args.visual.resolve()
    gt_path = args.gt.resolve()
    output_dir = args.output_dir.resolve()

    if not visual_path.exists():
        raise FileNotFoundError(f"Visual file not found: {visual_path}")
    if not gt_path.exists():
        raise FileNotFoundError(f"GT file not found: {gt_path}")

    out_visual, out_gt = ensure_output_dirs(output_dir, args.overwrite)

    with rasterio.open(visual_path) as visual_ds, rasterio.open(gt_path) as gt_ds:
        # Force GT onto VISUAL grid to guarantee exact alignment for every tile.
        with WarpedVRT(
            gt_ds,
            crs=visual_ds.crs,
            transform=visual_ds.transform,
            width=visual_ds.width,
            height=visual_ds.height,
            resampling=Resampling.nearest,
        ) as gt_on_visual:
            visual_profile = visual_ds.profile.copy()
            gt_profile = gt_ds.profile.copy()

            tile_count = 0
            for win in iter_windows(
                width=visual_ds.width,
                height=visual_ds.height,
                tile_size=args.tile_size,
                stride=args.stride,
                keep_remainder=args.keep_remainder,
            ):
                visual_arr = visual_ds.read(window=win)
                gt_arr = gt_on_visual.read(window=win)

                tile_transform = visual_ds.window_transform(win)
                tile_h = int(win.height)
                tile_w = int(win.width)

                name = f"tile_r{int(win.row_off)}_c{int(win.col_off)}.tif"

                vp = visual_profile.copy()
                vp.update(
                    height=tile_h,
                    width=tile_w,
                    transform=tile_transform,
                    count=visual_arr.shape[0],
                    dtype=visual_arr.dtype,
                )

                gp = gt_profile.copy()
                gp.update(
                    height=tile_h,
                    width=tile_w,
                    transform=tile_transform,
                    crs=visual_ds.crs,
                    count=gt_arr.shape[0],
                    dtype=gt_arr.dtype,
                )

                with rasterio.open(out_visual / name, "w", **vp) as dst:
                    dst.write(visual_arr)
                with rasterio.open(out_gt / name, "w", **gp) as dst:
                    dst.write(gt_arr)

                tile_count += 1

    print(f"Visual: {visual_path}")
    print(f"GT: {gt_path}")
    print(f"Output: {output_dir}")
    print(f"Tile size: {args.tile_size}, stride: {args.stride}")
    print(f"Tiles written: {tile_count}")


if __name__ == "__main__":
    main()
