# Predicting Children's Arithmetic Achievement from Cognitive and Structural MRI Features: Cross-Set Stability-Calibrated Residual Fusion (CSR-Fusion)

**Authors:** Fatih Çatalçam, Emirhan Selçen, İrem Kılıçtaş
**Date:** December 2026
**Code:** https://github.com/EmirhanSelcen/child-brain-hybrid
**Dataset:** https://doi.org/10.5281/zenodo.7866555

---

## Abstract

**Objective.** To test whether regional grey-matter volumes from structural MRI improve the prediction of children's arithmetic achievement beyond cognitive measures when models are applied to cohorts they have not seen.

**Methods.** We analysed open data from 536 children aged 7.5–15 years, pooled from six independent studies. In the proposed framework, Cross-Set Stability-Calibrated Residual Fusion (CSR-Fusion), a cognitive model first predicts standardized arithmetic scores from cognitive and demographic features. Seven a priori regional grey-matter volumes, residualized for age, sex and intracranial volume, then predict the residuals of the cognitive model. The MRI correction is added to the prediction with a single weight (α), which is selected by a harm-averse objective in an inner loop. Evaluation used fully nested leave-one-set-out validation. The incremental value of MRI was tested with a conditional permutation test, a set-cluster bootstrap, a random-effects meta-analysis and an equivalence test.

**Results.**
- The cognition-only model reached a mean R² of 0.335 (R² = 0.215 in the worst cohort). The MRI-only model reached R² = 0.093.
- Adding the full MRI correction did not change prediction reliably (mean ΔR² = −0.001; permutation p = 0.116; meta-analytic ΔR² = 0.007, 95% CI −0.017 to 0.031).
- CSR-Fusion did not outperform the cognition-only model (R² = 0.330). When the cohort of the youngest children was held out, the remaining cohorts favoured the MRI correction, and the method selected a large α that then harmed prediction in the held-out cohort.
- An exploratory extension that lets α depend on age reduced this loss (R² = 0.342), but the difference was not statistically significant.

**Conclusion.** In these data, seven regional grey-matter volumes did not provide a reliable predictive contribution beyond cognitive tests that generalized to unseen cohorts. Claims about the added value of MRI should be supported by cross-cohort validation and by worst-case performance.

**Keywords:** arithmetic achievement, structural MRI, grey-matter volume, residual learning, stacking, leave-one-site-out validation, multi-cohort data

---

## 1. Introduction

### 1.1 Problem

Arithmetic skill is an important determinant of school achievement and of later academic and occupational success. Cognitive tests (reading, vocabulary, non-verbal reasoning, number comparison) and brain imaging are used together to understand the sources of individual differences. A central question in educational neuroscience is whether brain imaging provides predictive power **beyond** cognitive tests that are easy to administer.

A review of studies that use machine learning on neuroimaging data to predict literacy and numeracy reports large variability across studies in both the algorithms used and the brain regions highlighted [9]. One reason for this variability is that most studies use random cross-validation within a single sample, so they do not test whether a model generalizes to a **different cohort**.

### 1.2 Reference study

The reference study for this course, Ataş (2023) [1], extracted features from MRI images with image processing, selected features with machine learning, and proposed a hybrid classifier that combines clustering, Random Forest, Logistic Regression and ensemble learning to classify children's academic achievement. The full text of the article was not accessible when this report was written, so the details of the method (how the components are combined, the validation design, the sample size and the accuracy obtained) are known only from the abstract. This report does **not copy** the method of the reference study. It keeps the idea of a hybrid, ensemble-based approach and develops a new framework aimed at a different question.

### 1.3 Aim and contribution of this study

We ask the following question: **To what extent, and how consistently, can regional grey-matter volumes from structural MRI predict the component of arithmetic achievement that cognitive tests do not explain, in a cohort the model has not seen?**

To answer it, we propose **CSR-Fusion** (*Cross-Set Stability-Calibrated Residual Fusion*). The framework works as follows:

1. A first prediction is made from cognitive and demographic features only.
2. MRI learns the **residual** of this prediction, that is, the part it does not explain.
3. The MRI correction is added to the prediction with a single weight (α), which is chosen according to how consistently the correction works across independent training cohorts **without causing harm**.

**Limits of the novelty claim.** Stacking [2, 3], learning on residuals [4], shrinkage of a second-stage correction [5] and leave-one-site-out validation are each established techniques, and we do not claim them as new. Our contribution is to combine them into a single calibrated estimator. This estimator measures the **incremental** contribution of MRI beyond cognition under the condition of generalizing to an unseen cohort, and it reverts automatically to a cognition-only model when the MRI contribution does not generalize. Our bounded literature search did not find a study that applies this framework to multi-cohort pediatric arithmetic data. This statement should be revisited after a full systematic search.

---

## 2. Methods

### 2.1 Dataset

The data are the open dataset published on Zenodo by Viesel-Nordmeyer and Prado (2023) [6] (https://doi.org/10.5281/zenodo.7866555, CC BY 4.0). Raw images for four of the cohorts are also available on OpenNeuro (ds001486, ds001894, ds002886, ds002424).

- **Sample:** **536 children and adolescents** aged 7.5–15 years.
- **Source:** pooled from six independent studies; raw images for four of them are available on OpenNeuro.

| Set | n | Country | Arithmetic test | Mean age | Proportion ADHD = "yes" |
|---|---|---|---|---|---|
| 1 | 53 | France | WJ-III | 8.5 | 1.00 |
| 2 | 42 | France | WJ-III | 11.1 | 1.00 |
| 3 | 132 | USA | CMAT | 11.3 | 0.82 |
| 4 | 185 | USA | WJ-III | 10.5 | 0.77 |
| 5 | 56 | USA | CMAT | 11.2 | 0.84 |
| 6 | 68 | USA | WJ-III | 10.3 | 0.40 |

- **Target variable:** `ZArithmetic`, the standardized arithmetic score. The data provider z-scored it **within each set** (each set has mean 0 and standard deviation 1). Models can therefore learn individual differences within sets, not level differences between sets.
- **Cognitive and demographic features:** age, sex and four standardized cognitive scores: reading (`Zreading`), symbolic number comparison (`Zcomparison`), non-verbal reasoning (`ZMatrix`) and vocabulary (`ZVocabulary`).
- **The ADHD variable was not included in the primary analysis.** All participants in Sets 1 and 2 are coded "yes", so the variable partly carries set and country information, and its meaning is unclear. The model with ADHD added is reported as an ablation.
- **MRI features:** seven a priori regions of interest (ROIs) from images that had undergone grey-matter segmentation and MNI normalization: left angular gyrus (AG), left hippocampus, left inferior frontal gyrus (IFG), left intraparietal sulcus (IPS), left middle temporal gyrus (MTG), right hippocampus and right IPS. Total intracranial volume (TIV) was also used.

### 2.2 Image quality control and feature extraction

- **Quality control:** all 536 images were checked for geometry (113×137×113 voxels, 1.5 mm, identical affine/MNI space), finite intensity values, participant-ID matching, and missing or duplicate records. All of them passed.
- **Feature extraction:** the mean regional grey-matter value was re-extracted from each image with the seven ROI masks.
- **Validation:** these values were compared with the published values (correlations in Table 2). **All models use the values we extracted ourselves.**

### 2.3 Proposed method: CSR-Fusion

For each child, the prediction is formed as:

```
ŷ = f_c(x_cognition) + α · f_m(x_MRI)
```

**Stage 1: Cognitive model (f_c).**
- **Inputs:** age, sex and the four cognitive z-scores. The target (`Arithmetic` or `ZArithmetic`) is never used as an input.
- **Model:** the average of the predictions of a Ridge regression (α = 1) and a Random Forest (300 trees, at least 4 samples per leaf). The Random Forest was added to capture non-linear effects of the cognitive variables, so that these effects do not leak into the residual and appear to be "explained" by MRI.

**Stage 2: Residual computation.**
- For each child, `r = y − f_c^OOF(x_cognition)` is computed.
- `f_c^OOF` is the prediction of a cognitive model that **never saw the child's set** (out-of-fold at the set level). In-sample predictions are not used.

**Stage 3: MRI residual model (f_m).**
- The seven ROI volumes are residualized for age, sex and TIV with a linear model estimated on the training data only. This prevents MRI from imitating the error of the cognitive model through age and head size.
- The residualized volumes are standardized.
- The residual is predicted with a Ridge regression (α = 10). Ridge was chosen for the second stage so that the coefficients stay interpretable and overfitting is limited when the signal is small.

**Stage 4: Calibration by stability (α).**
- α is searched over [0, 1] on a grid with step 0.01.
- Within the training sets, an inner leave-one-set-out loop computes, for each inner set *j*, the **relative change** in error caused by the MRI correction:

```
D_j(α) = MSE_j(α) / MSE_j(0) − 1        (D < 0: MRI reduces the error)
```

- α is the value that minimizes the pre-specified **harm-averse** objective:

```
J(α) = mean_j D_j(α) + λ · mean_j max(D_j(α), 0),     λ = 1
```

- The first term rewards the average gain. The second term additionally penalizes only the sets in which MRI **causes harm**.
- Because J(0) = 0, the method selects α = 0, i.e. the cognition-only model, when no α provides a consistent gain.
- Ties are resolved towards the smallest α.
- Because the relative change is used, natural differences in difficulty between sets (some sets are harder to predict overall) do not affect the selection of α.

### 2.4 Validation design: fully nested leave-one-set-out

No random train/test split was used. The `Set` variable was never given to any model as an input; it was used only to define the folds.

1. **Outer loop (evaluation):** one of the six sets is held out entirely as the test set and the remaining five sets are the training sets. This is repeated six times.
2. **Inner loop (selection of α):** each of the five training sets is in turn the inner test set *j*. f_c and f_m are trained on the remaining four sets, and D_j(α) is computed on *j*.
3. **Inner-inner loop (residual targets):** the residuals needed to train f_m in the inner loop are themselves produced by leave-one-set-out within the four-set training data. The labels of the inner test set *j* therefore never enter, by any route, the residuals evaluated on *j*.
4. **Final model:** f_c is trained on all outer training sets, out-of-fold residuals are produced at the set level, f_m is trained on these residuals, and the outer test set is predicted with the selected α.

Scalers, MRI residualization coefficients, the selection of α and all model parameters were estimated only on the training data of the relevant loop. **The outer test set was not used in any preprocessing, residual generation or parameter selection step.**

### 2.5 Models compared

| # | Model | Description |
|---|---|---|
| 1 | Dummy | Predicts 0 for every child (the set mean, because the target is z-scored within sets) |
| 2 | Cognition only | f_c (identical to the first stage of CSR-Fusion) |
| 3 | MRI only | Average of Ridge and RF; 7 ROIs + TIV |
| 4 | Early fusion | Average of Ridge and RF; all cognitive and MRI features in one model |
| 5 | Stacking (previous project baseline) | Ridge, RBF-SVR and RF combined by a RidgeCV meta-learner (`src/train_models.py`; includes ADHD) |
| 6 | Residual fusion, α = 1 | The full MRI correction is added |
| 7 | **CSR-Fusion** | Proposed method (harm-averse objective, λ = 1) |
| 8 | CSR, mean only | λ = 0: no stability term |
| 9 | CSR, V-REx-type objective | mean D + λ·SD(D) [8] |
| 10 | CSR, originally proposed objective | mean RMSE + λ·SD(RMSE) |
| 11 | CSR + α(age) | α = clip(a + b·(age − 11)/2, 0, 1); (a, b) selected in the inner loop with the same objective |
| 12 | Oracle α | α chosen afterwards on the outer test set; **an upper-bound diagnostic only**, not interpreted as a result |

### 2.6 Evaluation metrics and statistical analysis

**Metrics:** MAE, RMSE and R² for each outer test set. As summaries we report the mean over the six sets, the standard deviation across sets and the **worst-set R²**.

**Whether MRI provides additional information** was tested with four complementary methods:

1. **Conditional permutation test.** MRI rows (the ROI volumes together with their residualization covariates) were permuted **within sets**, while the cognitive features and labels were kept fixed, and the entire nested pipeline was rerun. This was repeated 1000 times, using the mean ΔR² (model − cognition only) as the test statistic. The one-sided p-value was computed as (1 + #{null ≥ observed}) / (B + 1).
2. **Set-cluster bootstrap.** Sets were resampled with replacement first, then the children within each sampled set (2000 replicates). 95% confidence intervals were computed for the mean ΔR² and for the mean child-level reduction in MSE.
3. **Random-effects meta-analysis.** The ΔR² of each set was pooled with the DerSimonian–Laird method [12], using the within-set bootstrap variance (500 replicates). Heterogeneity is reported as τ² and I².
4. **Equivalence test (TOST).** We checked whether the 90% bootstrap confidence interval lay within a pre-specified margin of ±0.01 ΔR².

The Wilcoxon signed-rank test across the six sets is also reported. With six observations, however, the smallest two-sided p-value this test can reach is 0.031, so it is not interpreted on its own.

**Negative controls:**
- (i) The whole analysis was repeated with the target permuted within sets (leakage check).
- (ii) The seven ROI volumes were replaced with Gaussian noise of the same shape, and CSR-Fusion was run 100 times.

**Ablations:**
- Random Forest instead of Ridge in the second stage,
- MRI not residualized (TIV used directly as a feature),
- ADHD added to the cognitive model,
- `Zcomparison` removed (because of possible construct overlap with arithmetic),
- λ = 0.5 and λ = 2.

### 2.7 Status of the analysis plan

- The primary model, the objective, λ, the grids, the comparisons and the ablations were fixed in `src/csr_fusion.py` before the code was run.
- However, the same dataset had been inspected in an earlier exploratory pilot (`src/page_pilot.py`). The findings in this report are therefore **exploratory**; a confirmatory test requires an independent dataset.
- All randomness was controlled with a fixed seed (42).

---

## 3. Results

### 3.1 Validation of feature extraction and leakage check

**Table 2.** Pearson correlation between our extracted ROI means and the published GMV values

| Left AG | Left hippocampus | Left IFG | Left IPS | Left MTG | Right hippocampus | Right IPS |
|---|---|---|---|---|---|---|
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- **Feature extraction:** the correlation is 1.000 (to six decimal places) for all seven regions. Our image-processing pipeline reproduced the published features exactly.
- **Leakage check:** when the target was permuted within sets, the mean R² of all models stayed close to zero (between −0.027 and +0.015). CSR-Fusion selected α = 0 in all six outer folds. There was no sign that the pipeline leaks label information into the outer test set.

### 3.2 Main comparison

**Table 3.** Outer leave-one-set-out results. Values are means over the six outer test sets; "Worst set" is the set with the lowest R².

| Model | MAE | RMSE | Mean R² | R² SD | Worst-set R² |
|---|---|---|---|---|---|
| Dummy (0) | 0.803 | 0.993 | 0.000 | 0.000 | 0.000 |
| MRI only | 0.760 | 0.939 | 0.093 | 0.218 | −0.196 |
| Cognition only | 0.662 | 0.807 | 0.335 | 0.104 | **0.215** |
| Early fusion | 0.659 | 0.804 | 0.337 | 0.142 | 0.134 |
| Stacking (previous baseline) | **0.648** | **0.790** | **0.354** | 0.188 | 0.128 |
| Residual fusion (α = 1) | 0.664 | 0.807 | 0.334 | 0.130 | 0.144 |
| **CSR-Fusion** | 0.665 | 0.810 | 0.330 | 0.116 | 0.171 |
| CSR, mean only (λ = 0) | 0.664 | 0.808 | 0.333 | 0.120 | 0.165 |
| CSR, V-REx-type objective | 0.664 | 0.809 | 0.331 | 0.110 | 0.193 |
| CSR, originally proposed objective | 0.665 | 0.810 | 0.329 | 0.113 | 0.180 |
| CSR + α(age) | 0.659 | 0.803 | 0.342 | 0.112 | 0.201 |
| *Oracle α (upper bound)* | *0.657* | *0.799* | *0.348* | *0.110* | *0.215* |

**Table 4.** R² by outer test set

| Model | Set 1 | Set 2 | Set 3 | Set 4 | Set 5 | Set 6 |
|---|---|---|---|---|---|---|
| Cognition only | 0.215 | 0.244 | 0.495 | 0.294 | 0.390 | 0.372 |
| MRI only | −0.196 | 0.047 | 0.230 | −0.013 | 0.440 | 0.049 |
| Early fusion | 0.134 | 0.262 | 0.515 | 0.284 | 0.477 | 0.351 |
| Stacking | 0.128 | 0.173 | 0.549 | 0.299 | 0.578 | 0.398 |
| Residual fusion (α = 1) | 0.144 | 0.262 | 0.507 | 0.284 | 0.431 | 0.375 |
| **CSR-Fusion** | 0.171 | 0.247 | 0.498 | 0.296 | 0.390 | 0.377 |
| CSR + α(age) | 0.201 | 0.268 | 0.509 | 0.288 | 0.414 | 0.372 |

![Figure 1](../reports/csr_fusion/figures_en/fig1_per_set_r2.png)

**Findings:**

- **Cognitive variables carry almost all of the predictive power.** The cognition-only model reached a mean R² of 0.335, whereas the MRI-only model reached R² = 0.093. The performance of the MRI model varies widely across sets: R² = 0.440 in Set 5 but R² = −0.196 in Set 1, i.e. worse than making no prediction at all in that set.
- **The model with the highest mean R² is stacking, the previous project baseline (0.354).** However, it also has the largest standard deviation across sets (0.188), and its worst-set R² (0.128) is clearly below that of the cognition-only model (0.215). The gain of stacking is concentrated in Sets 3 and 5. Stacking also uses the ADHD variable; in the ablation that adds ADHD to the cognitive model, the mean R² of the cognitive model rose to 0.346 (Table 7).
- **The pre-specified CSR-Fusion did not outperform the cognition-only model:** mean R² 0.330 versus 0.335. The difference comes almost entirely from Set 1 (ΔR² = −0.043). In the other five sets, CSR-Fusion is equal to or very slightly above the cognition-only model (ΔR² between 0 and +0.005).

### 3.3 Selection of α

**Table 5.** α selected in the inner loop of each outer fold (for CSR + α(age): a ; b)

| Held-out set | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| CSR-Fusion | 0.69 | 0.08 | 0.12 | 0.24 | 0.00 | 0.34 |
| CSR, mean only | 0.77 | 0.32 | 0.35 | 0.40 | 0.23 | 0.56 |
| CSR, V-REx-type | 0.39 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| CSR, originally proposed objective | 0.57 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 |
| CSR + α(age) (a ; b) | 0.70 ; 0.30 | 0.45 ; 0.30 | 0.70 ; 0.50 | 0.70 ; 0.50 | 0.60 ; 0.45 | 0.70 ; 0.50 |
| *Oracle α* | *0.00* | *1.00* | *0.85* | *0.28* | *1.00* | *0.57* |

![Figure 2](../reports/csr_fusion/figures_en/fig2_alpha_objective.png)

**Findings:**

- **Transfer across sets fails.** When Set 1 was held out, the inner objective of the remaining five sets clearly favoured the MRI correction: the minimum of J(α) was at α = 0.69, at approximately −0.024 (Figure 2). Yet the best α for Set 1 in hindsight (oracle) is **0**, meaning that MRI only causes harm in this set.
- **The opposite also occurred.** In Sets 2 and 5, where the oracle α is 1, CSR-Fusion behaved conservatively and selected 0.08 and 0, respectively.
- **The stability term shrinks α.** With a stability term (CSR-Fusion, V-REx-type and the originally proposed objective), the selected α values were systematically smaller than with the mean-only version. However, this shrinkage was not strong enough to prevent the erroneously large α for Set 1.
- **In the α(age) extension, the age slope was positive in every fold** (b = 0.30–0.50). The inner loop consistently preferred to give more weight to the MRI correction in older children and less in younger children.

### 3.4 Inference on the incremental contribution of MRI

**Table 6.** Paired comparisons. ΔR² = candidate − reference. CI = confidence interval.

| Comparison | Mean ΔR² | Sets improved | Bootstrap 95% CI | RE meta ΔR² [95% CI] | I² | Equiv. (±0.01) |
|---|---|---|---|---|---|---|
| Residual fusion (α=1) − cognition | −0.001 | 4/6 | [−0.043, 0.031] | 0.007 [−0.017, 0.031] | 0.36 | no |
| CSR-Fusion − cognition | −0.005 | 4/6 | [−0.027, 0.006] | 0.003 [−0.000, 0.006]ᵃ | 0.00 | no |
| CSR + α(age) − cognition | +0.007 | 3/6 | [−0.010, 0.025] | 0.008 [−0.005, 0.021] | 0.24 | no |
| CSR + α(age) − CSR-Fusion | +0.012 | 4/6 | [−0.003, 0.029] | 0.009 [−0.003, 0.022] | 0.41 | no |
| CSR-Fusion − CSR, mean only | −0.003 | 2/6 | [−0.009, 0.003] | −0.002 [−0.008, 0.003] | 0.56 | **yes** |
| CSR-Fusion − early fusion | −0.007 | 3/6 | [−0.049, 0.028] | −0.008 [−0.039, 0.023] | 0.72 | no |
| CSR-Fusion − stacking | −0.024 | 2/6 | [−0.104, 0.057] | −0.038 [−0.100, 0.024] | 0.78 | no |

ᵃ In Set 5 the selected α is 0, so the predictions of the two models are identical. This set, with zero variance, was excluded from the meta-analysis. Because the meta-analysis weights by inverse variance, Set 1 (ΔR² = −0.043), whose sample is small and whose estimate is imprecise, receives low weight. The pooled value is therefore higher than the unweighted mean (−0.005).

![Figure 3](../reports/csr_fusion/figures_en/fig3_permutation_null.png)

**Permutation test** (1000 permutations):
- **Residual fusion (α = 1):** the observed mean ΔR² was −0.0013. The expected value when MRI rows are permuted was −0.0105, i.e. the average cost of adding a meaningless correction. The observed value lies in the upper part of this null distribution but is not statistically significant (one-sided p = 0.116).
- **CSR-Fusion:** the observed ΔR² was −0.005 and the null mean −0.0006 (p = 0.981). There is no evidence that CSR-Fusion gained anything from MRI in this dataset.

**Noise control:** when the ROI volumes were replaced with Gaussian noise, the mean ΔR² of CSR-Fusion was −0.0008 (range −0.008 to +0.006 over 100 repetitions). α = 0 was selected in 67% of outer folds. With uninformative features, the method mostly falls back to "do not use MRI".

![Figure 4](../reports/csr_fusion/figures_en/fig4_delta_r2_forest.png)

### 3.5 Ablations

**Table 7.** Ablations. In each row, CSR-Fusion and the cognition-only model were rerun with the same setting.

| Ablation | Cognition R² | Residual (α=1) R² | CSR R² | CSR worst set | ΔR² (CSR − cognition) | Selected α (Sets 1…6) |
|---|---|---|---|---|---|---|
| Primary model | 0.335 | 0.334 | 0.330 | 0.171 | −0.005 | 0.69, 0.08, 0.12, 0.24, 0.00, 0.34 |
| Second-stage RF | 0.335 | 0.353 | 0.317 | 0.139 | −0.018 | 1.00, 0.72, 0.00, 0.25, 0.00, 0.49 |
| MRI not residualized | 0.335 | 0.331 | 0.326 | 0.156 | −0.010 | 0.71, 0.00, 0.00, 0.01, 0.00, 0.13 |
| ADHD added | 0.346 | 0.348 | 0.344 | 0.181 | −0.002 | 0.71, 0.23, 0.20, 0.28, 0.12, 0.37 |
| Zcomparison removed | 0.323 | 0.321 | 0.318 | 0.160 | −0.005 | 0.67, 0.12, 0.10, 0.16, 0.00, 0.33 |
| λ = 0.5 | 0.335 | 0.334 | 0.331 | 0.168 | −0.004 | 0.73, 0.19, 0.22, 0.31, 0.10, 0.43 |
| λ = 2 | 0.335 | 0.334 | 0.329 | 0.176 | −0.006 | 0.63, 0.00, 0.00, 0.12, 0.00, 0.19 |

**Findings:**
- CSR-Fusion did not outperform the cognition-only model in any ablation.
- **The most notable ablation is the use of a Random Forest in the second stage.** In this setting, residual fusion with α = 1 reached a mean R² of 0.353. CSR-Fusion, however, performed worst here (0.317), because it selected α = 1 when Set 1 was held out.
- **Other ablations:** not residualizing MRI made the results worse. Removing `Zcomparison` lowered all models by about 0.012 R² but did not change the relative contribution of MRI.
- **The results are not sensitive to λ.** The difference in R² between λ = 0.5, 1 and 2 is below 0.002.

---

## 4. Discussion

### 4.1 Main finding: structural ROIs did not add a reliable contribution beyond cognition

The central question of this study was whether seven regional grey-matter volumes can predict, in unseen cohorts, the component of arithmetic achievement that cognitive tests do not explain.

**For these data and these features, the answer is largely no.** When the full MRI correction was added (α = 1), the mean ΔR² was −0.001. Relative to the permutation null distribution, this value is slightly above chance (p = 0.116). The random-effects meta-analysis showed a small positive effect (+0.007), but its confidence interval includes zero (−0.017 to +0.031).

This result does not contradict the finding of the dataset's own article. Viesel-Nordmeyer and Prado (2023) [6] showed in the same sample that left IFG and MTG volumes are **statistically associated** with arithmetic. Our question is different: whether this association translates into **prediction** beyond cognition and whether it **generalizes** to another cohort.

An exploratory calculation shows that the upper bound on the contribution must be small. The in-sample partial correlations are about 0.11; the incremental R² obtainable from such values is at most about 0.11² × (1 − 0.35) ≈ 0.008. Distinguishing an effect of this size from zero is difficult in an external validation with six cohorts.

### 4.2 Why did CSR-Fusion not outperform the cognition-only model?

The core assumption of CSR-Fusion is that the stability of the MRI correction **across the training cohorts** is a good indicator that it will also work **in a new cohort**. The results show that this assumption does not hold in these data:

- **The method was wrong when Set 1 was held out.** Because all of the remaining five sets favoured MRI, the method selected a large α (0.69). Yet MRI only causes harm in Set 1 (oracle α = 0).
- **Set 1 differs from the other sets in several ways.** It is the youngest set (mean age 8.5 years), it is French, and all participants are coded ADHD = "yes". These factors cannot be separated from one another on the basis of a single set.
- **The more general problem:** in a test set without labels, a single global α cannot know in advance about a harm that is specific to that set.

The stability term worked in the expected direction: it shrank the selected α values. However, the difference between the mean-only version and CSR-Fusion lies within the ±0.01 equivalence margin (Table 6). It was therefore **not possible to show that the harm-averse stability term provides an additional benefit in this dataset**.

This finding reflects not the structure of the method but a violation of the assumption of **exchangeability between cohorts** in these data. Group-robust optimization methods [8, 10] are subject to the same limitation: they can only provide robustness against mixtures of the groups seen during training.

### 4.3 Age-dependent weighting: an exploratory clue

When α was allowed to depend on age, the inner loop selected a positive age slope in every fold: MRI was trusted more in older children. This extension:
- provided a mean gain of +0.012 ΔR² over CSR-Fusion and improved 4 of 6 sets,
- reduced the loss in Set 1 from −0.043 to −0.013,
- provided a mean gain of +0.007 ΔR² over the cognition-only model.

However, all confidence intervals include zero. In addition, the age idea was derived from the exploratory pilot on the same data (`src/page_pilot.py`). This finding is therefore **not a result but a hypothesis that must be tested on independent data**. Because age is confounded with set, country and test type in these data, the observed pattern may be a site difference as much as a developmental effect. Separating the two requires showing the age effect within sets as well (for example, by splitting each set at its median age).

### 4.4 On the stacking baseline

In terms of mean R², the best model was the previous stacking baseline of the project (0.354). This result should be interpreted with caution for two reasons:

1. **The gain is concentrated in a few sets and is unstable.** Most of the gain comes from Sets 3 and 5, while the worst-set R² (0.128) is far below that of the cognition-only model (0.215). When it is not known in advance how a model will behave in a new cohort, the worst case matters as much as the average.
2. **It uses the ADHD variable.** This variable is constant in Sets 1–2 and partly carries set information. When ADHD was added to the cognitive model, its mean R² rose from 0.335 to 0.346; this increase explains part of the gain of stacking.

### 4.5 Relation to the reference study

A numerical comparison with Ataş (2023) [1] was not possible, for three reasons:
- the target variable differs (classes of academic achievement in the reference study, a continuous arithmetic score here),
- the dataset is not known exactly,
- the validation design of the reference study could not be assessed without the full text of the article.

This study differs methodologically from the reference study in two respects:
1. it treats MRI as a correction applied to the residual of the cognitive model and explicitly calibrates the weight of this correction,
2. it evaluates with fully nested leave-one-set-out validation instead of a random split.

### 4.6 Limitations

1. **Statistical power is low.** There are only six independent sets, which limits both the selection of α (five inner sets) and inference across sets.
2. **The target variable was z-scored within sets.** The data provider performed this transformation using each entire set. The label mean and SD of the test set are therefore implicitly known. This affects all models equally but limits the interpretation of absolute R² values.
3. **Set, age, country, arithmetic test and ADHD coding are confounded with one another.** The cause of differences between sets cannot be determined.
4. **The MRI features consist of only seven a priori ROIs.** Voxel-level or network-based features were not examined. Voxel-based prediction studies on part of the same data have already been published.
5. **The data are cross-sectional.** No claim about "predicting future achievement" can be made.
6. **The findings are exploratory.** Although the analysis plan was fixed before the code was run, the dataset had been inspected in an earlier pilot study. One statistical correction was also made: the set with zero variance was excluded from the meta-analysis (see the note to Table 6).
7. **No image-level duplicate-participant check was performed.** It was not verified, using image similarity, that the same child does not appear in two different sets; the MRI archives were not available on the computer used for this analysis.
8. **The reference study was not fully assessed.** The full text of Ataş (2023) was not read.

### 4.7 Future work

1. **Test the α(age) extension in an independent pediatric cohort.** The hypothesis and the analysis plan should be preregistered.
2. **Separate developmental from site effects by testing the age effect within sets.**
3. **Apply harmonization methods such as ComBat [13] within folds and examine whether exchangeability between sets improves.**

---

## 5. Conclusion

In this study, the CSR-Fusion framework was proposed to measure the contribution of structural MRI to the prediction of arithmetic achievement beyond cognitive tests, and it was evaluated with fully nested leave-one-set-out validation on six independent cohorts comprising 536 children. The findings can be summarized in four points:

1. **Cognitive tests carry almost all of the explainable variance in arithmetic achievement.** The cognition-only model reached a mean R² of 0.34 and was the most stable model across sets.
2. **Seven regional grey-matter volumes did not provide a reliable predictive contribution beyond cognition.** The permutation test gave p = 0.12, and the meta-analytic ΔR² was 0.007 with a confidence interval that includes zero.
3. **The pre-specified CSR-Fusion did not outperform the cognition-only model.** The reason is that the MRI stability observed in the training sets did not transfer to Set 1, which consists of the youngest children.
4. **Allowing α to depend on age largely reduced this loss.** This extension is proposed as an exploratory hypothesis to be tested on independent data.

**Methodological lesson:** in multi-site neuroimaging studies, random cross-validation is not sufficient to claim the "added value" of a modality. In addition to average performance, worst-case performance across sets and generalization to an unseen cohort should also be reported.

---

## References

1. Ataş, P. K. (2023). Evaluate student achievement by classifying brain structure and its functionality with novel hybrid method. *Neural Computing and Applications*, 36, 3357–3368. https://doi.org/10.1007/s00521-023-09031-9
2. Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259.
3. Breiman, L. (1996). Stacked regressions. *Machine Learning*, 24(1), 49–64.
4. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
5. Copas, J. B. (1983). Regression, prediction and shrinkage. *Journal of the Royal Statistical Society: Series B*, 45(3), 311–335.
6. Viesel-Nordmeyer, N., & Prado, J. (2023). Arithmetic skills are associated with left fronto-temporal gray matter volume in 536 children and adolescents. *npj Science of Learning*, 8. https://doi.org/10.1038/s41539-023-00201-x
7. Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68.
8. Krueger, D., Caballero, E., Jacobsen, J.-H., Zhang, A., Binas, J., Zhang, D., Le Priol, R., & Courville, A. (2021). Out-of-distribution generalization via risk extrapolation (REx). *Proceedings of the 38th International Conference on Machine Learning (ICML)*.
9. Nakai, T., Tirou, C., & Prado, J. (2024). From brain to education through machine learning: Predicting literacy and numeracy skills from neuroimaging data. *Imaging Neuroscience*, 2, 1–24. https://doi.org/10.1162/imag_a_00219
10. Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). Distributionally robust neural networks for group shifts. *International Conference on Learning Representations (ICLR)*.
11. Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107.
12. DerSimonian, R., & Laird, N. (1986). Meta-analysis in clinical trials. *Controlled Clinical Trials*, 7(3), 177–188.
13. Fortin, J.-P., Cullen, N., Sheline, Y. I., Taylor, W. D., Aselcioglu, I., Cook, P. A., … Shinohara, R. T. (2018). Harmonization of cortical thickness measurements across scanners and sites. *NeuroImage*, 167, 104–120.


## Appendix A. Reproducibility

The code and results are available at https://github.com/EmirhanSelcen/child-brain-hybrid. All results can be reproduced with a fixed seed (42) using the commands below. Python 3.12; package versions are listed in `requirements.txt`.

1. Leakage check (about 1 minute):

```powershell
.\.venv\Scripts\python.exe src\csr_fusion.py --shuffle-target
```

2. Main analysis, tests and ablations (about 4 minutes):

```powershell
.\.venv\Scripts\python.exe src\csr_fusion.py
```

3. Figures (`--lang en` for English labels):

```powershell
.\.venv\Scripts\python.exe src\plot_csr.py --lang en
```

Output files (`reports/csr_fusion/`):
- `csr_report.json`: summary, selected α values, comparisons, permutation test, ablations
- `per_set_metrics.csv`: metrics per model and set
- `predictions.csv`: outer-fold predictions of all models for every child
- `figures/`, `figures_en/`: Figures 1–4 (Turkish and English labels)
