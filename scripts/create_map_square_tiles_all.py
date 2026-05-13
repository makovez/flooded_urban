#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Batch tiling for all scenes in data/events. "
            "For each *-visual.tif, the script expects a paired *-ndwi.tif."
        )
    )
    parser.add_argument(
        "--events-dir",
        type=Path,
        default=Path("data/events"),
        help="Directory that contains event folders",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/tiles_1024_aligned_all"),
        help="Root output directory. One subfolder per scene will be created.",
    )
    parser.add_argument(
        "--tile-script",
        type=Path,
        default=Path("scripts/create_map_square_tiles.py"),
        help="Path to single-scene tiling script",
    )
    parser.add_argument("--tile-size", type=int, default=1024, help="Tile size in pixels")
    parser.add_argument("--stride", type=int, default=1024, help="Stride in pixels")
    parser.add_argument(
        "--visual-suffix",
        default="-visual.tif",
        help="Suffix used to identify visual rasters",
    )
    parser.add_argument(
        "--gt-suffix",
        default="-ndwi.tif",
        help="Suffix used for GT rasters",
    )
    parser.add_argument(
        "--keep-remainder",
        action="store_true",
        help="Pass --keep-remainder to tile script",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Pass --overwrite to tile script for each scene output",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be processed without running tiling",
    )
    return parser.parse_args()


def resolve_with_fallback(primary: Path, fallback: Path) -> Path:
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    return primary


def collect_visual_files(events_dir: Path, visual_suffix: str) -> list[Path]:
    return sorted(p for p in events_dir.rglob(f"*{visual_suffix}") if p.is_file())


def scene_output_name(visual_file: Path, visual_suffix: str) -> str:
    name = visual_file.name
    return name[: -len(visual_suffix)] if name.endswith(visual_suffix) else visual_file.stem


def build_cmd(
    tile_script: Path,
    visual_file: Path,
    gt_file: Path,
    output_dir: Path,
    tile_size: int,
    stride: int,
    keep_remainder: bool,
    overwrite: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        str(tile_script),
        "--visual",
        str(visual_file),
        "--gt",
        str(gt_file),
        "--output-dir",
        str(output_dir),
        "--tile-size",
        str(tile_size),
        "--stride",
        str(stride),
    ]
    if keep_remainder:
        cmd.append("--keep-remainder")
    if overwrite:
        cmd.append("--overwrite")
    return cmd


def main() -> int:
    args = parse_args()

    events_dir = resolve_with_fallback(args.events_dir, Path("events")).resolve()
    output_root = resolve_with_fallback(args.output_root, Path("tiles_1024_aligned_all")).resolve()
    tile_script = args.tile_script.resolve()

    if not events_dir.exists():
        print(f"ERROR: events dir not found: {events_dir}", file=sys.stderr)
        return 1
    if not tile_script.exists():
        print(f"ERROR: tile script not found: {tile_script}", file=sys.stderr)
        return 1

    visuals = collect_visual_files(events_dir, args.visual_suffix)
    if not visuals:
        print("No visual files found.")
        return 0

    output_root.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped_missing_gt = 0
    failed = 0

    for visual_file in visuals:
        gt_file = Path(str(visual_file).replace(args.visual_suffix, args.gt_suffix))
        if not gt_file.exists():
            print(f"SKIP missing GT: {visual_file}")
            skipped_missing_gt += 1
            continue

        scene_name = scene_output_name(visual_file, args.visual_suffix)
        scene_out = output_root / scene_name

        cmd = build_cmd(
            tile_script=tile_script,
            visual_file=visual_file,
            gt_file=gt_file,
            output_dir=scene_out,
            tile_size=args.tile_size,
            stride=args.stride,
            keep_remainder=args.keep_remainder,
            overwrite=args.overwrite,
        )

        print(f"PROCESS {scene_name}")
        print(" ".join(cmd))

        if args.dry_run:
            processed += 1
            continue

        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print(f"FAILED {scene_name} (exit={result.returncode})", file=sys.stderr)
            failed += 1
            continue

        processed += 1

    print("\nSummary")
    print(f"Visual files found: {len(visuals)}")
    print(f"Processed: {processed}")
    print(f"Skipped missing GT: {skipped_missing_gt}")
    print(f"Failed: {failed}")
    print(f"Output root: {output_root}")

    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
