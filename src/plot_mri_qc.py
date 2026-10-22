"""Create a representative visual QC montage for the six MRI sets."""

from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_ROOT = PROJECT_ROOT / "data" / "mri_extracted"
OUTPUT = PROJECT_ROOT / "reports" / "mri_qc_montage.png"


def real_nifti_files(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*.nii")
        if "__MACOSX" not in path.parts and not path.name.startswith("._")
    )


roi_paths = real_nifti_files(IMAGE_ROOT / "ROIs")
roi_union = np.zeros(nib.load(str(roi_paths[0])).shape, dtype=bool)
for roi_path in roi_paths:
    roi_union |= np.asanyarray(nib.load(str(roi_path)).dataobj) > 0

representatives: list[tuple[int, Path, np.ndarray]] = []
for set_number in range(1, 7):
    paths = real_nifti_files(IMAGE_ROOT / f"Set{set_number}")
    path = paths[len(paths) // 2]
    representatives.append(
        (set_number, path, np.asanyarray(nib.load(str(path)).dataobj))
    )

vmax = float(
    np.percentile(np.concatenate([data[data > 0] for _, _, data in representatives]), 99.5)
)
z_index = roi_union.shape[2] // 2

fig, axes = plt.subplots(2, 3, figsize=(13.5, 9), constrained_layout=True)
for axis, (set_number, path, data) in zip(axes.flat, representatives):
    image_slice = np.rot90(data[:, :, z_index])
    roi_slice = np.rot90(roi_union[:, :, z_index])
    axis.imshow(image_slice, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
    if roi_slice.any():
        axis.contour(roi_slice, levels=[0.5], colors=["#ff3b30"], linewidths=0.8)
    axis.set_title(f"Set {set_number} — {path.name}", fontsize=9)
    axis.axis("off")

fig.suptitle(
    "MRI visual QC — representative MNI-normalized gray-matter maps\n"
    "Red contour: union of the seven project ROI masks",
    fontsize=14,
)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, dpi=180, facecolor="white")
plt.close(fig)
print(OUTPUT)
