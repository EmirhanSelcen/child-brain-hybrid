# Collaborator Guide

This document is the starting point for a collaborator reviewing the reference
study and helping develop the proposed novel method.

## 1. What the instructor asked for

The classroom recording was not perfectly clear, but the recoverable workflow
was consistent:

1. Choose and understand the research topic and reference paper.
2. Explain what the reference study did, step by step.
3. Identify the study's novelty relative to earlier methods.
4. Propose our own defensible novel or hybrid method.
5. Find and prepare the appropriate dataset.
6. Perform preprocessing with AI-assisted guidance, while documenting every
   decision rather than treating generated code as automatically correct.
7. Train the selected methods and compare them with suitable baselines.
8. Report validation design, results, limitations and the contribution clearly.

The instructor's three main questions to answer are:

- What are the steps of the study?
- What exactly did the study do?
- What is its novelty?

## 2. Reference study

Title:

> Evaluate student achievement by classifying brain structure and its
> functionality with novel hybrid method

Reference links:

- Springer: https://link.springer.com/article/10.1007/s00521-023-09031-9
- Dataset record: https://zenodo.org/records/7866555
- Related dataset paper: https://www.nature.com/articles/s41539-023-00201-x

Do not infer the paper's claims only from its title or abstract. Read the full
method and results sections when access is available. Record page/table/figure
references for every important claim.

## 3. Paper-analysis checklist

Create `docs/reference-study-analysis.md` and answer these headings in order:

### A. Research problem

- What is predicted or classified?
- What is the target variable and how is it defined?
- Why is the problem important?

### B. Dataset

- Number and age range of participants.
- Structural MRI, functional MRI and/or behavioral variables used.
- Inclusion/exclusion criteria.
- Train/test split and whether multiple sites or datasets are involved.
- Missing values, imbalance and possible confounders.

### C. Preprocessing

- MRI preprocessing steps and software.
- Image normalization, segmentation, smoothing or ROI extraction.
- Tabular preprocessing, scaling, encoding and feature selection.
- Whether preprocessing was fitted only on training data.

### D. Proposed method

- Draw the method as an input-to-output pipeline.
- List every algorithm and its role.
- Explain how clustering, Random Forest, Logistic Regression and ensemble
  learning are combined, if confirmed by the full text.
- Record hyperparameters and validation procedure.

### E. Novelty claimed by the authors

- Quote or closely paraphrase the explicit novelty statement with a citation.
- Identify whether the novelty is a new algorithm, a new combination of known
  algorithms, a new feature pipeline, a new dataset application or a new
  validation design.
- Compare the claimed method with the baselines used in the paper.
- Separate the authors' claim from our own assessment.

### F. Results and limitations

- Main metrics and best-performing model.
- Whether improvements are statistically or practically meaningful.
- Generalization, leakage, sample-size and site-bias risks.
- What remains unsolved and creates space for our method.

## 4. Current state of this repository

Completed:

- The full 3.183 GB Zenodo MRI package was downloaded locally and MD5 checked.
- All six sets were extracted locally: 536 MRI images.
- Seven real ROI masks were identified. Seven additional `._` entries in the
  ZIP were macOS metadata, not anatomical masks.
- All 536 images passed geometry, participant-ID and finite-value checks.
- MRI-derived ROI means reproduce the published GMV columns with correlations
  effectively equal to 1.0.
- A conventional stacking baseline is implemented and evaluated with
  leave-one-dataset-out validation.

Not yet completed:

- The proposed novel dual-stream method has not been implemented.
- A defensible literature-backed novelty statement has not been finalized.
- The new method has not yet been compared against the existing baselines.

The current stacking model is a baseline hybrid implementation. Do not call it
scientifically novel merely because it combines several existing estimators.

## 5. Proposed direction for our novelty

Working name:

> Set-Aware Dual-Stream Hybrid Stacking

Proposed structure:

1. MRI stream: seven image-derived gray-matter ROI features.
2. Cognitive stream: age, reading, comparison, matrix, vocabulary and related
   behavioral variables.
3. Train specialized base models separately for each stream.
4. Combine out-of-fold predictions with a reliability-weighted meta-model.
5. Keep `Set` out of the predictor features and use it for leave-one-set-out
   validation.
6. Compare cognitive-only, MRI-only, ordinary early fusion, conventional
   stacking and the proposed dual-stream method.
7. Add uncertainty or calibration analysis if it can be validated properly.

This is a proposed project-level contribution. Do not claim "world first" until
a current literature search supports that statement.

## 6. Git workflow for the collaborator

Accept the GitHub invitation, then run:

```powershell
git clone https://github.com/EmirhanSelcen/child-brain-hybrid.git
cd child-brain-hybrid
git switch -c fatih/reference-paper-analysis
```

Create and edit:

```text
docs/reference-study-analysis.md
```

When the analysis is ready:

```powershell
git add docs/reference-study-analysis.md
git commit -m "Analyze reference study and claimed novelty"
git push -u origin fatih/reference-paper-analysis
```

Then open a pull request into `main`. Do not commit MRI archives, extracted MRI
files, `.venv` or trained binary models.

## 7. Running the existing project

Create an environment and install packages:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The MRI archives are deliberately excluded from Git. Download them only when
image-level reproduction is needed:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\download_mri.ps1
```

Existing analysis commands:

```powershell
.\.venv\Scripts\python.exe src\audit_data.py
.\.venv\Scripts\python.exe src\preprocess_mri.py --output-dir data\processed
.\.venv\Scripts\python.exe src\plot_mri_qc.py
.\.venv\Scripts\python.exe src\train_models.py
```

Start with the paper analysis. Do not retrain or redesign the model until the
reference method and its novelty are documented clearly.
