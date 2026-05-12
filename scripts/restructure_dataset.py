#!/usr/bin/env python3
"""Restructure flood dataset with normalized event names and updated manifest."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


EXPECTED_OPTICAL_SUFFIX = "-visual.tif"
EXPECTED_GT_SUFFIX = "-ndwi-water-mask.tif"


def count_tif_files(root: Path) -> int:
    return sum(1 for p in root.rglob("*.tif") if p.is_file())


def count_suffix(root: Path, suffix: str) -> int:
    return sum(1 for p in root.rglob(f"*{suffix}") if p.is_file())


def load_mapping(mapping_path: Path) -> dict[str, str]:
    with mapping_path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    if not mapping:
        raise ValueError("Rename mapping is empty.")
    return mapping


def apply_event_renames(dataset_root: Path, mapping: dict[str, str], events_root: Path) -> list[tuple[str, str, str]]:
    events_root.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, str, str]] = []

    for old_name, new_name in mapping.items():
        src = dataset_root / old_name
        dst = events_root / new_name

        if src.exists() and dst.exists():
            results.append((old_name, new_name, "skipped_already_exists"))
            continue
        if not src.exists() and dst.exists():
            results.append((old_name, new_name, "already_migrated"))
            continue
        if not src.exists() and not dst.exists():
            results.append((old_name, new_name, "missing_source"))
            continue

        shutil.move(str(src), str(dst))
        results.append((old_name, new_name, "moved"))

    return results


def update_manifest(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    out["event_original"] = out["event"]
    out["event"] = out["event"].map(mapping).fillna(out["event"])

    out["tile_file_original"] = out["tile_file"]
    out["tile_file"] = out["tile_file"].astype(str)
    for old_name, new_name in mapping.items():
        out["tile_file"] = out["tile_file"].str.replace(
            f"{old_name}/", f"data/events/{new_name}/", regex=False
        )

    if "visual_output" in out.columns:
        out["visual_output_original"] = out["visual_output"]
        out["visual_output"] = out["visual_output"].astype(str)
        for old_name, new_name in mapping.items():
            out["visual_output"] = out["visual_output"].str.replace(
                f"{old_name}/", f"data/events/{new_name}/", regex=False
            )

    if "ndwi_mask_output" in out.columns:
        out["ndwi_mask_output_original"] = out["ndwi_mask_output"]
        out["ndwi_mask_output"] = out["ndwi_mask_output"].astype(str)
        for old_name, new_name in mapping.items():
            out["ndwi_mask_output"] = out["ndwi_mask_output"].str.replace(
                f"{old_name}/", f"data/events/{new_name}/", regex=False
            )

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Restructure flood dataset and rewrite manifest paths.")
    parser.add_argument("--dataset-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--mapping",
        type=Path,
        default=Path("config/event_rename_map.json"),
        help="Path to JSON old_event_name -> new_event_name mapping.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifest.csv"),
        help="Path to source manifest.csv",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=Path("metadata/manifest_normalized.csv"),
        help="Output normalized manifest path",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    mapping_path = (dataset_root / args.mapping).resolve() if not args.mapping.is_absolute() else args.mapping
    manifest_path = (dataset_root / args.manifest).resolve() if not args.manifest.is_absolute() else args.manifest
    out_manifest_path = (
        (dataset_root / args.out_manifest).resolve() if not args.out_manifest.is_absolute() else args.out_manifest
    )

    metadata_dir = out_manifest_path.parent
    metadata_dir.mkdir(parents=True, exist_ok=True)

    mapping = load_mapping(mapping_path)

    tif_before = count_tif_files(dataset_root)
    optical_before = count_suffix(dataset_root, EXPECTED_OPTICAL_SUFFIX)
    gt_before = count_suffix(dataset_root, EXPECTED_GT_SUFFIX)

    events_root = dataset_root / "data" / "events"
    rename_results = apply_event_renames(dataset_root, mapping, events_root)

    df = pd.read_csv(manifest_path)
    normalized_df = update_manifest(df, mapping)

    backup_manifest = metadata_dir / "manifest_original_backup.csv"
    if not backup_manifest.exists():
        shutil.copy2(manifest_path, backup_manifest)

    normalized_df.to_csv(out_manifest_path, index=False)

    rename_report_path = metadata_dir / "rename_report.csv"
    report_df = pd.DataFrame(rename_results, columns=["old_event", "new_event", "status"])
    report_df.to_csv(rename_report_path, index=False)

    tif_after = count_tif_files(dataset_root)
    optical_after = count_suffix(dataset_root, EXPECTED_OPTICAL_SUFFIX)
    gt_after = count_suffix(dataset_root, EXPECTED_GT_SUFFIX)

    summary = {
        "tif_before": tif_before,
        "tif_after": tif_after,
        "optical_before": optical_before,
        "optical_after": optical_after,
        "gt_before": gt_before,
        "gt_after": gt_after,
        "manifest_out": str(out_manifest_path.relative_to(dataset_root)),
        "rename_report": str(rename_report_path.relative_to(dataset_root)),
    }
    with (metadata_dir / "restructure_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
