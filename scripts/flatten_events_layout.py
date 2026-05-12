#!/usr/bin/env python3
"""Flatten event folders to: data/events/<event>/<acqid>-<date>-visual.tif and -ndwi.tif."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


OPTICAL_SUFFIX = "-visual.tif"
GT_SUFFIX = "-ndwi-water-mask.tif"
GT_SUFFIX_FLAT = "-ndwi.tif"


def resolve(base: Path, p: Path) -> Path:
    return (base / p).resolve() if not p.is_absolute() else p


def extract_codes_from_path(p: Path) -> tuple[str, str]:
    # Expected nested form: .../ard/<tile>/<grid>/<date>/<filename>
    parts = p.parts
    if "ard" in parts:
        i = parts.index("ard")
        if i + 2 < len(parts):
            tile_code = parts[i + 1]
            grid_code = parts[i + 2]
            return tile_code, grid_code
    return "na", "na"


def unique_base_name(event_dir: Path, base_name: str, grid_code: str, used: set[str]) -> str:
    candidate = base_name
    visual_name = f"{candidate}-visual.tif"
    ndwi_name = f"{candidate}-ndwi.tif"

    if (
        candidate not in used
        and not (event_dir / visual_name).exists()
        and not (event_dir / ndwi_name).exists()
    ):
        used.add(candidate)
        return candidate

    candidate = f"{base_name}-{grid_code}"
    visual_name = f"{candidate}-visual.tif"
    ndwi_name = f"{candidate}-ndwi.tif"
    if (
        candidate not in used
        and not (event_dir / visual_name).exists()
        and not (event_dir / ndwi_name).exists()
    ):
        used.add(candidate)
        return candidate

    idx = 2
    while True:
        candidate = f"{base_name}-{grid_code}-dup{idx}"
        visual_name = f"{candidate}-visual.tif"
        ndwi_name = f"{candidate}-ndwi.tif"
        if (
            candidate not in used
            and not (event_dir / visual_name).exists()
            and not (event_dir / ndwi_name).exists()
        ):
            used.add(candidate)
            return candidate
        idx += 1


def remove_empty_dirs(root: Path) -> None:
    for d in sorted([p for p in root.rglob("*") if p.is_dir()], key=lambda x: len(x.parts), reverse=True):
        try:
            d.rmdir()
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Flatten nested event structure into event-root tif files.")
    parser.add_argument("--dataset-root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=Path("metadata/manifest_normalized.csv"))
    parser.add_argument("--out-manifest", type=Path, default=Path("metadata/manifest_flattened.csv"))
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    manifest_path = resolve(dataset_root, args.manifest)
    out_manifest_path = resolve(dataset_root, args.out_manifest)
    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)

    required = {"event", "date", "tile_file"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    used_by_event: dict[str, set[str]] = {}
    status_rows: list[dict[str, str]] = []

    for idx, row in df.iterrows():
        event = str(row["event"])
        date = str(row["date"])
        optical_rel = Path(str(row["tile_file"]))
        optical_src = resolve(dataset_root, optical_rel)
        if not optical_src.exists():
            raise FileNotFoundError(f"Optical missing: {optical_src}")

        gt_src = optical_src.with_name(optical_src.name.replace(OPTICAL_SUFFIX, GT_SUFFIX))
        if not gt_src.exists():
            gt_src = optical_src.with_name(optical_src.name.replace(OPTICAL_SUFFIX, GT_SUFFIX_FLAT))
        if not gt_src.exists():
            raise FileNotFoundError(f"GT missing for {optical_src}")

        acqid = optical_src.name.split("-")[0]
        _, grid_code = extract_codes_from_path(optical_src)

        event_dir = dataset_root / "data" / "events" / event
        event_dir.mkdir(parents=True, exist_ok=True)

        used = used_by_event.setdefault(event, set())
        base_name = unique_base_name(event_dir, f"{acqid}-{date}", grid_code, used)

        optical_dst = event_dir / f"{base_name}-visual.tif"
        gt_dst = event_dir / f"{base_name}-ndwi.tif"

        if optical_src.resolve() != optical_dst.resolve():
            shutil.move(str(optical_src), str(optical_dst))
        if gt_src.resolve() != gt_dst.resolve():
            shutil.move(str(gt_src), str(gt_dst))

        df.at[idx, "tile_file"] = str(optical_dst.relative_to(dataset_root))
        if "visual_output" in df.columns:
            df.at[idx, "visual_output"] = str(optical_dst.relative_to(dataset_root))
        if "ndwi_mask_output" in df.columns:
            df.at[idx, "ndwi_mask_output"] = str(gt_dst.relative_to(dataset_root))

        status_rows.append(
            {
                "event": event,
                "date": date,
                "acqid": acqid,
                "new_base": base_name,
                "optical": str(optical_dst.relative_to(dataset_root)),
                "gt": str(gt_dst.relative_to(dataset_root)),
            }
        )

    # Remove nested folders and residual helper files under event trees.
    events_root = dataset_root / "data" / "events"
    for aux in events_root.rglob("*.aux.xml"):
        aux.unlink(missing_ok=True)
    for ds in events_root.rglob(".DS_Store"):
        ds.unlink(missing_ok=True)

    # Force-remove any leftover ard trees to keep the requested flat layout.
    for event_dir in [p for p in events_root.iterdir() if p.is_dir()]:
        ard_dir = event_dir / "ard"
        if ard_dir.exists():
            shutil.rmtree(ard_dir)

    remove_empty_dirs(events_root)

    df.to_csv(out_manifest_path, index=False)

    flat_report = pd.DataFrame(status_rows)
    flat_report_path = out_manifest_path.parent / "flatten_report.csv"
    flat_report.to_csv(flat_report_path, index=False)

    summary = {
        "manifest_in": str(manifest_path.relative_to(dataset_root)),
        "manifest_out": str(out_manifest_path.relative_to(dataset_root)),
        "flatten_report": str(flat_report_path.relative_to(dataset_root)),
        "scene_count": int(len(df)),
        "event_count": int(df["event"].nunique()),
    }
    with (out_manifest_path.parent / "flatten_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
