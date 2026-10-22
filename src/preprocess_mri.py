"""Quality-control MNI-normalized gray-matter MRI files and extract ROI means."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_ROOT = PROJECT_ROOT / "data" / "mri_extracted"
DEFAULT_PARTICIPANTS = PROJECT_ROOT / "data" / "raw" / "participants.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed"

SET_PREFIX = {
    1: "P",
    2: "D",
    3: "sub-",
    4: "1894sub-",
    5: "2886sub-",
    6: "2424sub-",
}

SET_PADDING = {1: 0, 2: 0, 3: 3, 4: 3, 5: 3, 6: 2}


def participant_id_from_filename(filename: str, set_number: int) -> str:
    match = re.search(r"sub-(\d+)", filename)
    if not match:
        raise ValueError(f"Cannot parse participant number from {filename}")
    number = int(match.group(1))
    padding = SET_PADDING[set_number]
    suffix = f"{number:0{padding}d}" if padding else str(number)
    return f"{SET_PREFIX[set_number]}{suffix}"


def real_nifti_files(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*.nii")
        if "__MACOSX" not in path.parts and not path.name.startswith("._")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--participants", type=Path, default=DEFAULT_PARTICIPANTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sets", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    participants = pd.read_csv(args.participants)
    participants = participants[participants["Set"].isin(args.sets)].copy()

    roi_paths = real_nifti_files(args.image_root / "ROIs")
    if len(roi_paths) != 7:
        raise RuntimeError(f"Expected 7 real ROI masks, found {len(roi_paths)}")

    masks: dict[str, np.ndarray] = {}
    reference_shape: tuple[int, ...] | None = None
    reference_affine: np.ndarray | None = None
    for roi_path in roi_paths:
        roi_img = nib.load(str(roi_path))
        roi_data = np.asanyarray(roi_img.dataobj)
        masks[roi_path.stem] = roi_data > 0
        if reference_shape is None:
            reference_shape = roi_img.shape
            reference_affine = roi_img.affine
        elif roi_img.shape != reference_shape or not np.allclose(
            roi_img.affine, reference_affine
        ):
            raise RuntimeError(f"ROI geometry mismatch: {roi_path}")

    qc_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    duplicate_ids: list[str] = []
    seen_ids: set[str] = set()

    for set_number in args.sets:
        image_paths = real_nifti_files(args.image_root / f"Set{set_number}")
        for image_path in image_paths:
            participant_id = participant_id_from_filename(image_path.name, set_number)
            if participant_id in seen_ids:
                duplicate_ids.append(participant_id)
            seen_ids.add(participant_id)

            image = nib.load(str(image_path))
            data = np.asanyarray(image.dataobj)
            finite = np.isfinite(data)
            geometry_matches = bool(
                image.shape == reference_shape
                and np.allclose(image.affine, reference_affine)
            )
            qc_rows.append(
                {
                    "Participant_ID": participant_id,
                    "Set": set_number,
                    "image_path": str(image_path.relative_to(PROJECT_ROOT)),
                    "shape": "x".join(map(str, image.shape)),
                    "voxel_size_mm": "x".join(
                        f"{value:g}" for value in image.header.get_zooms()[:3]
                    ),
                    "dtype": str(data.dtype),
                    "geometry_matches_rois": geometry_matches,
                    "finite_fraction": float(finite.mean()),
                    "nan_count": int(np.isnan(data).sum()),
                    "negative_count": int((data < 0).sum()),
                    "nonzero_voxels": int((data != 0).sum()),
                    "intensity_min": float(np.nanmin(data)),
                    "intensity_max": float(np.nanmax(data)),
                    "intensity_mean": float(np.nanmean(data)),
                }
            )

            features: dict[str, object] = {
                "Participant_ID": participant_id,
                "Set": set_number,
            }
            if geometry_matches:
                for roi_name, mask in masks.items():
                    features[f"image_GMV_{roi_name}"] = float(data[mask].mean())
            feature_rows.append(features)

    qc = pd.DataFrame(qc_rows).sort_values(["Set", "Participant_ID"])
    features = pd.DataFrame(feature_rows).sort_values(["Set", "Participant_ID"])
    expected_ids = set(participants["Participant_ID"])
    actual_ids = set(features["Participant_ID"])
    missing_images = sorted(expected_ids - actual_ids)
    unexpected_images = sorted(actual_ids - expected_ids)

    merged = participants.merge(
        features, on=["Participant_ID", "Set"], how="left", validate="one_to_one"
    )
    roi_checks: dict[str, dict[str, float | int]] = {}
    for roi_name in masks:
        published_column = f"GMV_{roi_name}"
        extracted_column = f"image_GMV_{roi_name}"
        valid = merged[[published_column, extracted_column]].dropna()
        difference = (valid[published_column] - valid[extracted_column]).abs()
        roi_checks[roi_name] = {
            "n": int(len(valid)),
            "correlation": float(valid[published_column].corr(valid[extracted_column])),
            "max_absolute_error": float(difference.max()),
            "mean_absolute_error": float(difference.mean()),
        }

    qc.to_csv(args.output_dir / "mri_qc.csv", index=False)
    merged.to_csv(args.output_dir / "participants_with_image_roi_features.csv", index=False)

    summary = {
        "sets": args.sets,
        "expected_participants": int(len(participants)),
        "images_found": int(len(qc)),
        "unique_image_ids": int(len(actual_ids)),
        "real_roi_masks": sorted(masks),
        "reference_shape": list(reference_shape or ()),
        "reference_affine": (reference_affine.tolist() if reference_affine is not None else []),
        "all_geometry_matches": bool(qc["geometry_matches_rois"].all()),
        "all_values_finite": bool((qc["finite_fraction"] == 1.0).all()),
        "total_nan_count": int(qc["nan_count"].sum()),
        "total_negative_count": int(qc["negative_count"].sum()),
        "missing_images": missing_images,
        "unexpected_images": unexpected_images,
        "duplicate_ids": sorted(set(duplicate_ids)),
        "roi_reproduction": roi_checks,
    }
    (args.output_dir / "mri_preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
