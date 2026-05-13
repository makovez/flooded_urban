#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create train/val/test splits from scene-tiled folders. "
            "Expected input layout: <input_root>/<scene>/{visual,gt}/*.tif"
        )
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/tiles_1024_aligned_all"),
        help="Root folder that contains per-scene tile folders",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/dataset_1024_split"),
        help="Output dataset root",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--transfer",
        choices=["hardlink", "copy", "symlink", "move"],
        default="hardlink",
        help="How to place files in split folders",
    )
    parser.add_argument(
        "--split-by",
        choices=["scene", "tile"],
        default="scene",
        help="scene: all tiles of a scene stay in one split; tile: random by tile",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"Ratios must sum to 1.0, got {total}")


def resolve_with_fallback(primary: Path, fallback: Path) -> Path:
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    return primary


def find_scenes(input_root: Path) -> list[Path]:
    scenes = []
    for p in sorted(input_root.iterdir()):
        if not p.is_dir():
            continue
        if (p / "visual").is_dir() and (p / "gt").is_dir():
            scenes.append(p)
    return scenes


def paired_tiles(scene_dir: Path) -> list[tuple[Path, Path, str]]:
    visual_dir = scene_dir / "visual"
    gt_dir = scene_dir / "gt"

    visual_files = sorted(visual_dir.glob("*.tif"))
    pairs: list[tuple[Path, Path, str]] = []
    for v in visual_files:
        g = gt_dir / v.name
        if g.exists():
            pairs.append((v, g, v.name))
    return pairs


def assign_splits(items: list[str], train_ratio: float, val_ratio: float, seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    split_map: dict[str, str] = {}
    for i, item in enumerate(shuffled):
        if i < n_train:
            split_map[item] = "train"
        elif i < n_train + n_val:
            split_map[item] = "val"
        else:
            split_map[item] = "test"

    # Ensure all splits exist when dataset is tiny.
    if n > 0 and n_train == 0:
        split_map[shuffled[0]] = "train"
    if n > 1 and n_val == 0:
        split_map[shuffled[1 if len(shuffled) > 1 else 0]] = "val"
    if n > 2 and n_test == 0:
        split_map[shuffled[2 if len(shuffled) > 2 else -1]] = "test"

    return split_map


def prepare_output(output_root: Path, overwrite: bool) -> None:
    if output_root.exists() and overwrite:
        shutil.rmtree(output_root)

    for split in ("train", "val", "test"):
        (output_root / split / "visual").mkdir(parents=True, exist_ok=True)
        (output_root / split / "gt").mkdir(parents=True, exist_ok=True)


def place_file(src: Path, dst: Path, transfer: str) -> None:
    if transfer == "copy":
        shutil.copy2(src, dst)
        return
    if transfer == "symlink":
        dst.symlink_to(src.resolve())
        return
    if transfer == "move":
        shutil.move(str(src), str(dst))
        return

    # hardlink default: same data blocks, no payload duplication.
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def copy_pairs(
    scene_pairs: dict[str, list[tuple[Path, Path, str]]],
    output_root: Path,
    split_by: str,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    transfer: str,
) -> tuple[int, dict[str, int], list[tuple[str, str, str, str, str]]]:
    rows: list[tuple[str, str, str, str, str]] = []
    split_counts = {"train": 0, "val": 0, "test": 0}
    total = 0

    if split_by == "scene":
        scene_names = sorted(scene_pairs.keys())
        scene_to_split = assign_splits(scene_names, train_ratio, val_ratio, seed)

        for scene_name, pairs in scene_pairs.items():
            split = scene_to_split[scene_name]
            for v_path, g_path, tile_name in pairs:
                out_name = f"{scene_name}__{tile_name}"
                out_v = output_root / split / "visual" / out_name
                out_g = output_root / split / "gt" / out_name
                place_file(v_path, out_v, transfer)
                place_file(g_path, out_g, transfer)
                rows.append((split, scene_name, out_name, str(out_v), str(out_g)))
                split_counts[split] += 1
                total += 1
    else:
        all_items: list[tuple[str, Path, Path, str]] = []
        for scene_name, pairs in scene_pairs.items():
            for v_path, g_path, tile_name in pairs:
                all_items.append((scene_name, v_path, g_path, tile_name))

        keys = [f"{scene}::{tile}" for scene, _, _, tile in all_items]
        key_to_split = assign_splits(keys, train_ratio, val_ratio, seed)

        for scene_name, v_path, g_path, tile_name in all_items:
            key = f"{scene_name}::{tile_name}"
            split = key_to_split[key]
            out_name = f"{scene_name}__{tile_name}"
            out_v = output_root / split / "visual" / out_name
            out_g = output_root / split / "gt" / out_name
            place_file(v_path, out_v, transfer)
            place_file(g_path, out_g, transfer)
            rows.append((split, scene_name, out_name, str(out_v), str(out_g)))
            split_counts[split] += 1
            total += 1

    return total, split_counts, rows


def write_manifest(output_root: Path, rows: list[tuple[str, str, str, str, str]]) -> None:
    manifest_path = output_root / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "scene", "tile_name", "visual_path", "gt_path"])
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    input_root = resolve_with_fallback(args.input_root, Path("tiles_1024_aligned_all")).resolve()
    output_root = args.output_root.resolve()

    if not input_root.exists():
        print(f"ERROR: input root not found: {input_root}")
        return 1

    scenes = find_scenes(input_root)
    if not scenes:
        print("ERROR: no valid scene folders found with visual/gt subfolders")
        return 1

    scene_pairs: dict[str, list[tuple[Path, Path, str]]] = {}
    for scene_dir in scenes:
        scene_name = scene_dir.name
        pairs = paired_tiles(scene_dir)
        if not pairs:
            print(f"WARN: no paired tiles found in scene {scene_name}")
            continue
        scene_pairs[scene_name] = pairs

    if not scene_pairs:
        print("ERROR: no paired tiles found in input")
        return 1

    prepare_output(output_root, args.overwrite)
    total, split_counts, rows = copy_pairs(
        scene_pairs=scene_pairs,
        output_root=output_root,
        split_by=args.split_by,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        transfer=args.transfer,
    )
    write_manifest(output_root, rows)

    print(f"Input root: {input_root}")
    print(f"Output root: {output_root}")
    print(f"Split by: {args.split_by}")
    print(f"Transfer mode: {args.transfer}")
    print(f"Scenes used: {len(scene_pairs)}")
    print(f"Total paired tiles copied: {total}")
    print(f"Train tiles: {split_counts['train']}")
    print(f"Val tiles: {split_counts['val']}")
    print(f"Test tiles: {split_counts['test']}")
    print(f"Manifest: {output_root / 'split_manifest.csv'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
