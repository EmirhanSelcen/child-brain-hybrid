# Child Brain Hybrid Modeling

This project evaluates whether pediatric brain-region gray-matter volumes and
cognitive variables predict standardized arithmetic performance.

## Dataset

- Source: https://zenodo.org/records/7866555
- Local raw file: `data/raw/participants.csv`
- MRI archives: `data/mri_archives/Set1.zip` through `Set6.zip`
- ROI masks: `data/mri_archives/ROIs.zip`
- Target: `ZArithmetic`
- Grouping variable: `Set`

All six MRI archives were checked against the MD5 values published by Zenodo.
They contain one preprocessed, MNI-normalized gray-matter NIfTI image for each
of the 536 participants. Keep the ZIP archives unchanged as the source copy;
extract working copies into a separate processed-data directory when beginning
image preprocessing.

## MRI preprocessing and quality control

The source archives remain unchanged in `data/mri_archives`. Working copies are
in `data/mri_extracted`. The preprocessing/QC script verifies image geometry,
finite intensities, participant identifiers, duplicates and missing scans. It
then extracts the mean gray-matter value from each of the seven ROI masks and
checks those values against the features published in `participants.csv`.

```powershell
.\.venv\Scripts\python.exe src\preprocess_mri.py --output-dir data\processed
.\.venv\Scripts\python.exe src\plot_mri_qc.py
```

Outputs:

- `data/processed/mri_qc.csv`
- `data/processed/participants_with_image_roi_features.csv`
- `data/processed/mri_preprocessing_summary.json`
- `reports/mri_qc_montage.png`

The raw file is never overwritten. Preprocessing is fitted inside each training
fold to prevent leakage.

## Models

- Regression baselines: Ridge, RBF-SVR, Random Forest
- Hybrid regression: stacking of all three baselines
- Classification baselines: Logistic Regression, RBF-SVM, Random Forest
- Hybrid classification: stacking of all three baselines

Classification uses three explicit bands of standardized arithmetic score:
low (`z < -0.5`), typical (`-0.5 <= z <= 0.5`), and high (`z > 0.5`).
These thresholds are a modeling choice and must be reported as such.

## Validation

Outer validation uses leave-one-dataset-out folds (`GroupKFold`, grouped by
`Set`). This is stricter than a random split and tests whether the model
generalizes to an unseen contributing dataset.

## Run

```powershell
.\.venv\Scripts\python.exe src\audit_data.py
.\.venv\Scripts\python.exe src\train_models.py
```
