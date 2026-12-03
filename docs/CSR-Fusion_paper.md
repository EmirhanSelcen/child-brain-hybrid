# Does Structural MRI Add to Cognitive Tests in Predicting Children's Arithmetic Achievement? A Cross-Cohort Evaluation with Stability-Calibrated Residual Fusion

**Authors:** Fatih Çatalçam¹, Emirhan Selçen¹, İrem Kılıçtaş¹
¹ Department of Computer Engineering, Istanbul Arel University, Istanbul, Türkiye
**Corresponding author:** Fatih Çatalçam
**Code:** https://github.com/EmirhanSelcen/child-brain-hybrid
**Dataset:** https://doi.org/10.5281/zenodo.7866555

## Abstract

Structural brain measures are associated with children's arithmetic skills, but whether they improve prediction beyond inexpensive cognitive tests, and whether any improvement transfers to new cohorts, remains unclear. We propose Cross-Set Stability-Calibrated Residual Fusion (CSR-Fusion), a hybrid framework in which a cognitive model first predicts arithmetic achievement, a second model learns the cognitive model's out-of-fold residuals from regional grey-matter volumes, and the MRI correction is added with a single weight selected by a harm-averse criterion across independent training cohorts. We evaluated the framework on open data from 536 children and adolescents (7.5–15 years) pooled from six cohorts, using fully nested leave-one-cohort-out validation, conditional permutation tests, a cohort-cluster bootstrap, a random-effects meta-analysis and equivalence testing. Cognitive measures alone reached a mean out-of-cohort R² of 0.335 (worst cohort 0.215); seven a priori grey-matter volumes alone reached 0.093. Adding the full MRI correction did not change performance reliably (mean ΔR² = −0.001; permutation p = 0.116; meta-analytic ΔR² = 0.007, 95% CI −0.017 to 0.031). CSR-Fusion did not outperform the cognition-only model (R² = 0.330), because the cohorts available for training favoured the MRI correction when the youngest cohort was held out, where the correction was harmful. An exploratory age-dependent weight reduced this loss (R² = 0.342) without a reliable gain. In these data, regional grey-matter volumes provided no predictive increment over cognition that generalized across cohorts, and claims of added value should be supported by cross-cohort and worst-case evaluation.

**Keywords:** arithmetic achievement · structural MRI · grey-matter volume · residual learning · stacking · leave-one-site-out validation · domain shift

## 1. Introduction

Arithmetic skill is a cornerstone of school achievement, and neuroimaging studies have linked individual differences in arithmetic to the structure and function of fronto-parietal, temporal and medial temporal regions in the developing brain [1, 2]. In the largest pooled structural sample to date, Viesel-Nordmeyer and Prado [3] showed in 536 children and adolescents that arithmetic skill is uniquely associated with grey-matter volume in the left inferior frontal and middle temporal gyri, after controlling for age, sex, language and intelligence.

An association, however, is not the same as useful prediction. Educational neuroscience increasingly asks whether brain measures can predict academic outcomes, and a recent review of machine-learning studies of literacy and numeracy reported large heterogeneity in algorithms, validation schemes and implicated brain circuits [4]. Two questions are rarely answered together. First, do brain measures add predictive information **beyond** cognitive tests that are cheap to administer? Second, does any such gain hold when the model is applied to a **cohort it has never seen**, with a different scanner, country or test battery?

Hybrid machine-learning models are a natural tool for combining brain and behavioural information. Ataş [5], for example, combined clustering, Random Forest, Logistic Regression and ensemble learning on MRI-derived features to classify students' achievement. A complementary question is how much each modality contributes on its own, and whether that contribution holds when a model is applied to a cohort that was not used for training.

In this paper we make three contributions:

1. We propose **CSR-Fusion** (Cross-Set Stability-Calibrated Residual Fusion), a hybrid framework in which MRI is used only to correct what a cognitive model cannot explain. The weight of this correction is calibrated by its stability across independent training cohorts, so the framework falls back to a cognition-only model when the MRI correction does not generalize.
2. We evaluate the framework with fully nested leave-one-cohort-out validation on six cohorts. The incremental value of MRI is tested with conditional permutation tests, a cohort-cluster bootstrap, a random-effects meta-analysis and an equivalence test.
3. We report a transparent negative result together with its mechanism. Cognitive tests carry nearly all predictable variance, and MRI stability observed in some cohorts fails to transfer to the youngest cohort. An exploratory age-dependent weight suggests a testable hypothesis for future work.

## 2. Related work

**Brain structure and arithmetic.** Reviews of developmental imaging describe arithmetic as relying on parietal magnitude systems, fronto-parietal control regions and medial temporal structures involved in fact retrieval, with a shift across development [1, 2]. Structural studies have mostly used hypothesis-driven regions of interest, and the pooled analysis of Viesel-Nordmeyer and Prado [3], whose open data we use, found left fronto-temporal rather than parietal or hippocampal effects.

**Predicting arithmetic from neuroimaging.** Data-driven, cross-validated models have predicted arithmetic scores from whole-brain grey-matter volume in children [6], and connectome-based models have predicted subtraction and multiplication skills from functional connectivity and individualized structural similarity in a cohort of 132 children aged 8–15 years [7]. These studies validate within single cohorts and predict from brain data rather than testing the increment over cognition. The incremental question has been asked in other domains: Öztekin et al. [8] tested whether neuroimaging adds to neurocognitive assessment in the machine-learning diagnosis of ADHD. Data-driven cognitive profiles of children who struggle at school have also been related to brain structure [9], but such profiles have not been used to calibrate brain-based prediction.

**Stacking, residual learning and robustness across sites.** Stacked generalization [10, 11] combines the predictions of several learners; fitting a second learner to the residuals of a first is the idea behind gradient boosting [12]; and scaling a second-stage correction by a shrinkage factor is a classical remedy for over-optimistic prediction [13]. Using cross-fitted residuals to estimate the contribution of one block of variables after another is formalized in double/debiased machine learning [14]. For data pooled from several sites, distributionally robust optimization targets the worst group [15], risk extrapolation penalizes the variance of risks across environments [16], and harmonization methods such as ComBat remove scanner effects [17]. Recent work also shows that brain–cognition associations can change with age, so that age acts as a moderator rather than only a confound [18].

Table 1 summarizes the studies closest to ours. They differ in sample, brain measures and, above all, in the question asked: whether brain structure is associated with arithmetic, whether it predicts arithmetic within one sample, or whether it adds to other information. None of them asks whether a brain-based increment over cognition transfers to cohorts that were not used for training.

**Table 1.** Studies most closely related to the present work

| Study | Sample | Brain data | Approach | Question |
|---|---|---|---|---|
| Viesel-Nordmeyer & Prado [3] | 536 children and adolescents, 6 cohorts | Structural MRI (grey-matter volume) | Whole-brain and ROI regression | Association of grey matter with arithmetic |
| Ataş [5] | Children, OpenNeuro data | Structural and functional MRI, intelligence measures | Hybrid classifier: clustering, Random Forest, Logistic Regression, ensemble | Classification of achievement |
| Zhang et al. [6] | Children and adolescents | Structural MRI (whole-brain grey-matter volume) | Cross-validated predictive models, transcriptomic association | Prediction of arithmetic ability |
| Li et al. [7] | 132 children aged 8–15 | Task fMRI connectivity, individualized structural similarity | Connectome-based predictive modelling | Prediction of subtraction and multiplication skills |
| Öztekin et al. [8] | Young children | Neuroimaging and neurocognitive measures | Machine learning | Incremental value of imaging for ADHD diagnosis |
| Nakai et al. [4] | Review | Various | Review of machine-learning studies | Prediction of literacy and numeracy |
| **This study** | 536 children and adolescents, 6 cohorts | Structural MRI (7 a priori ROIs) | Stability-calibrated residual fusion | Cross-cohort increment of MRI over cognition |

To our knowledge, based on a bounded literature search, no study has combined these elements to estimate the cross-cohort incremental value of structural MRI over cognition for children's arithmetic. CSR-Fusion uses established components, and we do not claim them as new. Its contribution is a calibrated estimator for this specific question, together with an evaluation design that exposes when the increment fails to generalize.

## 3. Materials and methods

### 3.1 Data and features

We used the open dataset of Viesel-Nordmeyer and Prado [3] (Zenodo, https://doi.org/10.5281/zenodo.7866555, CC BY 4.0), which pools 536 children and adolescents aged 7.5–15 years from six independent cohorts (Table 2). The target was the standardized arithmetic score, which the data provider z-scored **within each cohort**. Models can therefore learn individual differences within cohorts, not level differences between them.

Cognitive and demographic predictors were age, sex and four standardized scores: reading, symbolic number comparison, non-verbal reasoning (matrices) and vocabulary. An ADHD indicator is distributed with the data but is coded "yes" for every participant in Cohorts 1 and 2, so it partly encodes cohort and country; it was excluded from the primary analysis and examined in an ablation.

**Table 2.** Cohort characteristics

| Cohort | n | Country | Arithmetic test | Mean age (y) | Proportion ADHD = "yes" |
|---|---|---|---|---|---|
| 1 | 53 | France | WJ-III | 8.5 | 1.00 |
| 2 | 42 | France | WJ-III | 11.1 | 1.00 |
| 3 | 132 | USA | CMAT | 11.3 | 0.82 |
| 4 | 185 | USA | WJ-III | 10.5 | 0.77 |
| 5 | 56 | USA | CMAT | 11.2 | 0.84 |
| 6 | 68 | USA | WJ-III | 10.3 | 0.40 |

The cognitive scores, like the target, are distributed as z-scores within each cohort. Table 3 describes the remaining variables. Cohorts differ in age (mean 8.5 years in Cohort 1 against 10.3–11.3 years elsewhere), sex ratio and head size, and the correlation between left IFG volume and arithmetic ranges from −0.10 in Cohort 1 to 0.48 in Cohort 5, whereas the correlation between non-verbal reasoning and arithmetic is consistently positive (0.35–0.57).

**Table 3.** Descriptive statistics by cohort (mean (SD); r = Pearson correlation with the arithmetic score)

| Cohort | Age (y) | Male (%) | TIV (cm³) | Left IFG GMV | Left MTG GMV | Left IPS GMV | r (arithmetic, IFG) | r (arithmetic, matrices) |
|---|---|---|---|---|---|---|---|---|
| 1 | 8.47 (0.35) | 70 | 1513 (129) | 0.44 (0.05) | 0.49 (0.05) | 0.49 (0.05) | −0.10 | 0.39 |
| 2 | 11.05 (1.25) | 45 | 1476 (126) | 0.41 (0.05) | 0.46 (0.05) | 0.44 (0.07) | 0.40 | 0.51 |
| 3 | 11.26 (1.46) | 47 | 1423 (146) | 0.41 (0.05) | 0.46 (0.05) | 0.44 (0.06) | 0.28 | 0.54 |
| 4 | 10.48 (1.62) | 52 | 1416 (129) | 0.41 (0.05) | 0.46 (0.05) | 0.44 (0.06) | 0.15 | 0.35 |
| 5 | 11.20 (1.64) | 43 | 1429 (159) | 0.40 (0.05) | 0.46 (0.06) | 0.44 (0.07) | 0.48 | 0.53 |
| 6 | 10.34 (0.94) | 94 | 1471 (137) | 0.42 (0.05) | 0.48 (0.04) | 0.46 (0.06) | 0.26 | 0.57 |
| All | 10.58 (1.60) | 56 | 1440 (140) | 0.41 (0.05) | 0.47 (0.05) | 0.45 (0.06) | 0.22 | 0.46 |

All 536 grey-matter images (segmented and MNI-normalized by the data provider) passed our quality control: identical geometry (113 × 137 × 113 voxels, 1.5 mm isotropic, same affine), finite intensities, matching participant identifiers and no missing or duplicate scans. We extracted the mean grey-matter value within the seven a priori regions of interest released with the data: left angular gyrus, left hippocampus, left inferior frontal gyrus (IFG), left intraparietal sulcus (IPS), left middle temporal gyrus (MTG), right hippocampus and right IPS. The extracted values correlated at r = 1.000 with the published values for all seven regions, and they were used in all models together with total intracranial volume (TIV).

### 3.2 CSR-Fusion and nested validation

Fig. 1 gives an overview of the framework.

![Figure 1](../reports/csr_fusion/figures_paper/fig0_pipeline.png)

**Fig. 1** Overview of CSR-Fusion. A cognitive model produces a prediction and out-of-fold residuals; an MRI model learns the residuals from residualized regional volumes; the weight of the MRI correction is calibrated across training cohorts; the prediction is evaluated on a cohort that was held out from every fitting step.

For a child with cognitive features x_c and MRI features x_m, CSR-Fusion predicts

```
ŷ = f_c(x_c) + α · f_m(x_m),    α ∈ [0, 1]                                        (1)
```

**Cognitive model.** f_c averages the predictions of a ridge regression (penalty 1) and a Random Forest (300 trees, minimum leaf size 4) trained on age, sex and the four cognitive scores. The Random Forest captures non-linear cognitive effects, so that they do not remain in the residual and appear to be explained by MRI.

**Residual targets.** For each training child, r = y − f_c^OOF(x_c), where f_c^OOF is a cognitive model that never saw that child's cohort.

**MRI correction.** The seven regional volumes are residualized on age, sex and TIV with a linear model fitted on the training data, standardized, and passed to a ridge regression (penalty 10) that predicts r. Residualization keeps MRI from re-expressing age and head-size effects; ridge keeps coefficients interpretable when the signal is weak.

**Stability calibration.** α is chosen on a grid of step 0.01 by an inner leave-one-cohort-out loop. For each inner held-out cohort j, the relative change in error caused by the MRI correction is

```
D_j(α) = MSE_j(α) / MSE_j(0) − 1                                                   (2)
```

and α minimizes the pre-specified harm-averse objective

```
J(α) = mean_j D_j(α) + λ · mean_j max(D_j(α), 0),    λ = 1                          (3)
```

The first term rewards average gains; the second penalizes cohorts in which the correction is harmful. Because J(0) = 0, the method returns α = 0, the cognition-only model, when no weight yields a consistent gain. Using relative rather than absolute error removes differences in intrinsic difficulty between cohorts. Ties are broken towards the smaller α.

**Nested validation.** Cohort membership was used only to define folds and was never a predictor. The **outer loop** holds out each of the six cohorts in turn for evaluation. Within the five training cohorts, an **inner loop** holds out each cohort j to compute D_j(α). The residual targets used to train f_m in the inner loop are produced by an **inner-inner** leave-one-cohort-out loop over the remaining four cohorts, so that no cohort contributes labels to residuals evaluated on it. All scalers, residualization coefficients, model parameters and α were estimated within the corresponding training data only; the outer held-out cohort entered no fitting step. Avoiding such selection effects is essential for unbiased error estimates [19, 20]. Algorithm 1 summarizes the procedure, and Table 4 lists all model settings, which were fixed before the analysis.

**Algorithm 1.** CSR-Fusion with fully nested leave-one-cohort-out validation

```
for each cohort k (outer loop):
    T ← the five remaining cohorts
    for each cohort j in T (inner loop):
        U ← T without j
        r_U ← y_U − leave-one-cohort-out predictions of f_c within U     (inner-inner loop)
        fit f_c on U; fit f_m on (MRI_U, r_U)
        D_j(α) ← MSE_j(α) / MSE_j(0) − 1  for α = 0, 0.01, ..., 1
    α* ← argmin_α  mean_j D_j(α) + λ · mean_j max(D_j(α), 0)
    r_T ← y_T − leave-one-cohort-out predictions of f_c within T
    fit f_c on T; fit f_m on (MRI_T, r_T)
    predict cohort k:  ŷ_k = f_c(x_k) + α* · f_m(MRI_k)
report MAE, RMSE and R² for every held-out cohort k
```

**Table 4.** Model settings (fixed before the analysis)

| Component | Algorithm | Settings |
|---|---|---|
| Cognitive model f_c | Average of ridge regression and Random Forest | Ridge penalty 1; 300 trees, minimum leaf size 4, √p features per split |
| MRI correction f_m | Ridge regression | Penalty 10; inputs residualized on age, sex and TIV, then standardized |
| Calibration | Grid search over α | α ∈ {0, 0.01, …, 1}; harm-averse objective, λ = 1; ties broken towards smaller α |
| Age-dependent extension | Grid search over (a, b) | a ∈ {0, 0.05, …, 1}, b ∈ {−0.5, −0.45, …, 0.5}; age centred at 11 y, scaled by 2 y |
| Baseline stacking | Ridge, RBF SVR, Random Forest with RidgeCV meta-learner | 5-fold internal stacking; includes the ADHD indicator |
| Statistics | Permutation, bootstrap, meta-analysis | 1000 permutations; 2000 cohort-cluster bootstrap replicates; 500 within-cohort replicates; seed 42 |


### 3.3 Comparators and statistical analysis

We compared CSR-Fusion with: a dummy model predicting 0 (the cohort mean); the cognition-only model f_c; an MRI-only model (ridge and Random Forest average on the seven volumes and TIV); early fusion of all cognitive and MRI features in the same learner; a stacking ensemble (ridge, RBF support vector regression and Random Forest combined by a cross-validated ridge meta-learner, including the ADHD indicator); residual fusion with α = 1; and three alternative calibration objectives: mean only (λ = 0), a variance penalty in the spirit of risk extrapolation [16] (mean D + λ·SD(D)), and an RMSE-based objective (mean RMSE + λ·SD(RMSE)). As an exploratory extension, **CSR + α(age)** lets the weight vary with age, α = clip(a + b·(age − 11)/2, 0, 1), with (a, b) chosen by the same objective. An oracle that chooses α on the held-out cohort itself is reported only as an upper-bound diagnostic.

For each held-out cohort we computed MAE, RMSE and R², and we summarize the mean, the standard deviation and the worst cohort. The incremental value of MRI was assessed in four ways. (i) A **conditional permutation test** permuted the MRI block (volumes and their residualization covariates) within cohorts, kept cognitive features and labels fixed, and reran the full nested pipeline 1000 times; the statistic was the mean ΔR² against the cognition-only model. (ii) A **cohort-cluster bootstrap** (2000 replicates, resampling cohorts and then children) gave 95% confidence intervals for the mean ΔR². (iii) A **random-effects meta-analysis** pooled per-cohort ΔR² with the DerSimonian–Laird estimator [21] using within-cohort bootstrap variances; a cohort in which both compared models made identical predictions has zero variance and was excluded. (iv) An **equivalence test** (TOST) asked whether the 90% bootstrap interval lay within ±0.01 ΔR². With six cohorts a Wilcoxon signed-rank test cannot reach p < 0.031, so it was not interpreted alone.

Two negative controls were run: the whole analysis with the target permuted within cohorts (leakage check), and CSR-Fusion with the seven volumes replaced by Gaussian noise (100 repetitions). Ablations replaced the second-stage ridge by a Random Forest, skipped MRI residualization, added the ADHD indicator, removed number comparison (which may overlap with arithmetic) and set λ to 0.5 and 2.

The primary model, objective, grids, comparators and ablations were fixed in code before the analysis was run. The same data had, however, been examined in an earlier exploratory pilot, so all results should be regarded as exploratory. All random processes used a fixed seed.

## 4. Results

Two sanity checks preceded the main analysis. With the target permuted within cohorts, all models had a mean R² between −0.027 and 0.015, and CSR-Fusion selected α = 0 in every outer fold, indicating no leakage from the held-out cohort. With Gaussian noise in place of the regional volumes, CSR-Fusion changed R² by −0.0008 on average (range −0.008 to 0.006 over 100 repetitions) and selected α = 0 in 67% of outer folds.

Table 5 summarizes out-of-cohort performance, Fig. 2 shows each cohort, and Appendix A (Tables A1–A3) lists every model in every cohort. The cognition-only model reached a mean R² of 0.335 and was the most stable model, with the best worst-cohort R² (0.215). The MRI-only model reached 0.093 on average but varied from R² = 0.440 in Cohort 5 to −0.196 in Cohort 1. The stacking ensemble had the highest mean R² (0.354) but also the largest variability across cohorts (SD 0.188) and a worst-cohort R² of 0.128; its gains were concentrated in Cohorts 3 and 5. CSR-Fusion reached 0.330, slightly below the cognition-only model; the difference came almost entirely from Cohort 1 (ΔR² = −0.043), while the other cohorts changed by 0 to +0.005.

**Table 5.** Out-of-cohort performance (mean over the six held-out cohorts)

| Model | MAE | RMSE | Mean R² | SD of R² | Worst-cohort R² |
|---|---|---|---|---|---|
| Dummy (0) | 0.803 | 0.993 | 0.000 | 0.000 | 0.000 |
| MRI only | 0.760 | 0.939 | 0.093 | 0.218 | −0.196 |
| Cognition only | 0.662 | 0.807 | 0.335 | 0.104 | **0.215** |
| Early fusion | 0.659 | 0.804 | 0.337 | 0.142 | 0.134 |
| Stacking ensemble | **0.648** | **0.790** | **0.354** | 0.188 | 0.128 |
| Residual fusion (α = 1) | 0.664 | 0.807 | 0.334 | 0.130 | 0.144 |
| **CSR-Fusion** | 0.665 | 0.810 | 0.330 | 0.116 | 0.171 |
| CSR, mean only (λ = 0) | 0.664 | 0.808 | 0.333 | 0.120 | 0.165 |
| CSR, variance penalty | 0.664 | 0.809 | 0.331 | 0.110 | 0.193 |
| CSR, RMSE-based objective | 0.665 | 0.810 | 0.329 | 0.113 | 0.180 |
| CSR + α(age) | 0.659 | 0.803 | 0.342 | 0.112 | 0.201 |
| *Oracle α (upper bound)* | *0.657* | *0.799* | *0.348* | *0.110* | *0.215* |

![Figure 1](../reports/csr_fusion/figures_paper/fig1_per_set_r2.png)

**Fig. 2** Out-of-cohort R² of selected models. Each dot is one held-out cohort; horizontal bars show the mean over the six cohorts. Cognitive measures alone are the most stable; MRI-based models lose most in Cohort 1, the youngest cohort.

The calibration step explains why CSR-Fusion did not improve on cognition alone (Table 6, Fig. 3). When Cohort 1 was held out, the five training cohorts consistently favoured the MRI correction, and the inner objective reached its minimum at α = 0.69 (J ≈ −0.024). In Cohort 1 itself, however, the best weight in hindsight was 0: the correction only harmed prediction. The opposite occurred for Cohorts 2 and 5, where the oracle weight was 1 but CSR-Fusion selected 0.08 and 0. Stability-based objectives consistently selected smaller weights than the mean-only objective, but not small enough to prevent the error in Cohort 1. In the age-dependent extension the slope b was positive in every fold (0.30–0.50): the inner loop always preferred to rely more on MRI in older children.

**Table 6.** Weight selected in each outer fold (CSR + α(age): intercept a ; age slope b)

| Held-out cohort | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| CSR-Fusion | 0.69 | 0.08 | 0.12 | 0.24 | 0.00 | 0.34 |
| CSR, mean only | 0.77 | 0.32 | 0.35 | 0.40 | 0.23 | 0.56 |
| CSR, variance penalty | 0.39 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| CSR, RMSE-based objective | 0.57 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 |
| CSR + α(age) | 0.70 ; 0.30 | 0.45 ; 0.30 | 0.70 ; 0.50 | 0.70 ; 0.50 | 0.60 ; 0.45 | 0.70 ; 0.50 |
| *Oracle α* | *0.00* | *1.00* | *0.85* | *0.28* | *1.00* | *0.57* |

![Figure 2](../reports/csr_fusion/figures_paper/fig2_alpha_objective.png)

**Fig. 3** Inner objective J(α) for each outer fold; dots mark the selected weight. When Cohort 1 is held out, the training cohorts favour a large MRI weight (α = 0.69), although the correction is harmful in Cohort 1 itself.

Table 7 and Figs. 4 and 5 report the inferential tests. Adding the full MRI correction changed R² by −0.001 on average, with a bootstrap interval from −0.043 to 0.031 and a pooled random-effects estimate of 0.007 (95% CI −0.017 to 0.031). In the permutation test the observed value lay above the null mean of −0.0105, which reflects the cost of adding an uninformative correction, but it was not significant (p = 0.116). For CSR-Fusion the observed ΔR² was −0.005 against a null mean of −0.0006 (p = 0.981). None of the comparisons was equivalent to zero within ±0.01, except that CSR-Fusion and its mean-only variant were equivalent to each other. The age-dependent weight improved on CSR-Fusion by 0.012 on average (four of six cohorts; 95% CI −0.003 to 0.029) and reduced the loss in Cohort 1 from −0.043 to −0.013.

**Table 7.** Paired comparisons (ΔR² = candidate − reference)

| Comparison | Mean ΔR² | Cohorts improved | Bootstrap 95% CI | RE meta ΔR² [95% CI] | I² | Equiv. (±0.01) |
|---|---|---|---|---|---|---|
| Residual fusion (α=1) − cognition | −0.001 | 4/6 | [−0.043, 0.031] | 0.007 [−0.017, 0.031] | 0.36 | no |
| CSR-Fusion − cognition | −0.005 | 4/6 | [−0.027, 0.006] | 0.003 [0.000, 0.006]ᵃ | 0.00 | no |
| CSR + α(age) − cognition | +0.007 | 3/6 | [−0.010, 0.025] | 0.008 [−0.005, 0.021] | 0.24 | no |
| CSR + α(age) − CSR-Fusion | +0.012 | 4/6 | [−0.003, 0.029] | 0.009 [−0.003, 0.022] | 0.41 | no |
| CSR-Fusion − CSR, mean only | −0.003 | 2/6 | [−0.009, 0.003] | −0.002 [−0.008, 0.003] | 0.56 | **yes** |
| CSR-Fusion − early fusion | −0.007 | 3/6 | [−0.049, 0.028] | −0.008 [−0.039, 0.023] | 0.72 | no |
| CSR-Fusion − stacking | −0.024 | 2/6 | [−0.104, 0.057] | −0.038 [−0.100, 0.024] | 0.78 | no |

ᵃ Cohort 5 (α = 0, identical predictions, zero variance) is excluded from the meta-analysis; inverse-variance weighting gives the imprecise Cohort 1 estimate (−0.043) low weight, so the pooled value exceeds the unweighted mean.

![Figure 3](../reports/csr_fusion/figures_paper/fig4_delta_r2_forest.png)

**Fig. 4** Per-cohort change in R² relative to the cognition-only model, with the random-effects pooled estimate and its 95% confidence interval. Left: full MRI correction (α = 1). Right: CSR-Fusion.

![Figure 4](../reports/csr_fusion/figures_paper/fig3_permutation_null.png)

**Fig. 5** Null distributions of the mean ΔR² when the MRI block is permuted within cohorts (1000 permutations); the vertical line marks the observed value.

Although the MRI correction did not improve prediction, its direction was stable (Table 8). Across the six outer folds the second-stage coefficients of the left IFG (mean 0.083) and left MTG (mean 0.097) were positive in every fold, whereas the left angular gyrus and left hippocampus were negative in every fold, and the intraparietal regions were close to zero. This pattern matches the left fronto-temporal association reported for the same data [3]: the brain signal is reproducible in direction but too small in magnitude to improve out-of-cohort prediction.

**Table 8.** Coefficients of the MRI correction model across the six outer folds (standardized, residualized volumes)

| Region | Mean | SD | Minimum | Maximum | Folds with positive sign |
|---|---|---|---|---|---|
| Left IFG | 0.083 | 0.019 | 0.060 | 0.101 | 6/6 |
| Left MTG | 0.097 | 0.017 | 0.068 | 0.113 | 6/6 |
| Right hippocampus | 0.020 | 0.037 | −0.046 | 0.059 | 5/6 |
| Right IPS | 0.013 | 0.020 | −0.002 | 0.052 | 4/6 |
| Left IPS | −0.037 | 0.024 | −0.073 | 0.000 | 1/6 |
| Left angular gyrus | −0.056 | 0.013 | −0.073 | −0.035 | 0/6 |
| Left hippocampus | −0.059 | 0.022 | −0.082 | −0.023 | 0/6 |

No ablation changed the conclusions (Table 9). With a Random Forest as the second stage, residual fusion with α = 1 reached R² = 0.353, but CSR-Fusion fell to 0.317 because it selected α = 1 when Cohort 1 was held out. Skipping residualization lowered performance. Adding the ADHD indicator raised the cognition-only model to 0.346, which accounts for part of the advantage of the stacking ensemble. Removing number comparison lowered all models by about 0.012 without changing the contribution of MRI, and results were insensitive to λ.

**Table 9.** Ablations (each row reruns the cognition-only model and CSR-Fusion with the stated change)

| Setting | Cognition R² | Residual (α=1) R² | CSR R² | CSR worst cohort | ΔR² (CSR − cognition) |
|---|---|---|---|---|---|
| Primary | 0.335 | 0.334 | 0.330 | 0.171 | −0.005 |
| Second stage: Random Forest | 0.335 | 0.353 | 0.317 | 0.139 | −0.018 |
| MRI not residualized | 0.335 | 0.331 | 0.326 | 0.156 | −0.010 |
| ADHD indicator added | 0.346 | 0.348 | 0.344 | 0.181 | −0.002 |
| Number comparison removed | 0.323 | 0.321 | 0.318 | 0.160 | −0.005 |
| λ = 0.5 | 0.335 | 0.334 | 0.331 | 0.168 | −0.004 |
| λ = 2 | 0.335 | 0.334 | 0.329 | 0.176 | −0.006 |

## 5. Discussion

In six cohorts of children and adolescents, four short cognitive tests and age explained about a third of the variance in arithmetic achievement in unseen cohorts, and seven regional grey-matter volumes added no reliable increment. This does not contradict the association reported by Viesel-Nordmeyer and Prado in the same data [3]: a statistically robust partial association can be too small to improve out-of-cohort prediction. With in-sample partial correlations of about 0.11 for the left IFG and MTG, the attainable increment is roughly 0.11² × (1 − 0.35) ≈ 0.008, close to the meta-analytic estimate and well below what six cohorts can distinguish from zero.

CSR-Fusion assumes that an MRI correction which is stable across the training cohorts will also help in a new cohort. Our results show where this assumption breaks. Cohort 1 is the youngest cohort, it is French, and all its children are coded ADHD = "yes"; when it was held out, the other cohorts agreed that MRI helped, and the method trusted them. A single global weight cannot anticipate a harm that is specific to an unlabelled target cohort. Robust objectives such as group distributionally robust optimization [15] and risk extrapolation [16] share this limitation: they protect against mixtures of the groups seen in training, not against a group that differs in an unseen way. The stability penalty did shrink the selected weights, but it was statistically equivalent to the mean-only criterion, so its benefit could not be demonstrated here.

The age-dependent weight consistently assigned more trust to MRI in older children and halved the loss in the youngest cohort. This is compatible with evidence that brain–cognition relations can change with age [18] and with developmental accounts of arithmetic [1, 2]. However, the idea emerged from an exploratory pilot on the same data, its gains were not statistically reliable, and age is confounded with cohort, country and test in this sample. It should be treated as a hypothesis to be tested within cohorts and in independent data.

The stacking ensemble achieved the best average accuracy but the worst behaviour in the most different cohort, partly because it used an indicator that encodes cohort membership. For educational neuroscience, where models are meant to be applied to new schools and populations, we recommend reporting the worst-cohort performance and the increment over a cognition-only model alongside average accuracy, using leave-one-cohort-out validation. A numerical comparison with the hybrid classifier of Ataş [5] was not possible, because that study classified a differently defined achievement outcome, so the accuracy figures are not directly comparable.

The coefficient analysis adds a nuance to the negative result. The MRI model consistently assigned positive weights to the left IFG and MTG and negative weights to the angular gyrus and hippocampus once cognition was accounted for, so the structural signal is not noise: it is a stable but weak association that does not survive the step from explanation to prediction in a new cohort. For educational practice this suggests that, at least for regional grey-matter volume in this age range, brief cognitive assessments remain the more informative and far less costly basis for identifying children at risk of low arithmetic achievement, and that imaging markers should be judged by their increment over such assessments.

This study has several limitations. Only six cohorts were available, which limits both the calibration step and inference across cohorts. The target was z-scored within each cohort by the data provider, so absolute R² values must be interpreted with care. Cohort, age, country, arithmetic test and ADHD coding are confounded. Only seven a priori regions were analysed; voxel-wise or network features might behave differently, although such models have been studied on overlapping data [6, 7]. The data are cross-sectional, and no image-level check for participants appearing in more than one cohort was performed. Finally, although the analysis plan was fixed in code before it was run, the data had been examined in a pilot, so the findings are exploratory.

Three steps follow directly for future work: testing the age-dependent weight in an independent pediatric cohort with a preregistered plan; testing the age effect within cohorts to separate development from site; and applying harmonization [17] inside the validation folds to examine whether it makes cohorts more exchangeable.

## 6. Conclusion

CSR-Fusion offers a transparent way to ask how much, and how consistently, a brain-imaging modality adds to cognitive tests when a model meets a new cohort. Applied to 536 children from six cohorts, it shows that regional grey-matter volumes did not improve the prediction of arithmetic achievement beyond cognition, and that agreement among training cohorts can be a misleading guide for a cohort that differs in age and site. Claims about the added value of neuroimaging for educational prediction should be supported by cross-cohort and worst-case evaluation.

## Appendix A. Supplementary results

This appendix reports the per-cohort results behind the summaries in the main text. All values come from the outer leave-one-cohort-out loop; no value was computed on data used for fitting.

**Table A1.** R² in each held-out cohort

| Model | Cohort 1 | Cohort 2 | Cohort 3 | Cohort 4 | Cohort 5 | Cohort 6 |
|---|---|---|---|---|---|---|
| Dummy (0) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| MRI only | −0.196 | 0.047 | 0.230 | −0.013 | 0.440 | 0.049 |
| Cognition only | 0.215 | 0.244 | 0.495 | 0.294 | 0.390 | 0.372 |
| Early fusion | 0.134 | 0.262 | 0.515 | 0.284 | 0.477 | 0.351 |
| Stacking ensemble | 0.128 | 0.173 | 0.549 | 0.299 | 0.578 | 0.398 |
| Residual fusion (α = 1) | 0.144 | 0.262 | 0.507 | 0.284 | 0.431 | 0.375 |
| **CSR-Fusion** | 0.171 | 0.247 | 0.498 | 0.296 | 0.390 | 0.377 |
| CSR, mean only (λ = 0) | 0.165 | 0.254 | 0.503 | 0.296 | 0.402 | 0.378 |
| CSR, variance penalty | 0.193 | 0.244 | 0.495 | 0.294 | 0.390 | 0.372 |
| CSR, RMSE-based objective | 0.180 | 0.244 | 0.495 | 0.294 | 0.390 | 0.372 |
| CSR + α(age) | 0.201 | 0.268 | 0.509 | 0.288 | 0.414 | 0.372 |
| *Oracle α (upper bound)* | 0.215 | 0.262 | 0.507 | 0.296 | 0.431 | 0.378 |

**Table A2.** Mean absolute error (MAE) in each held-out cohort

| Model | Cohort 1 | Cohort 2 | Cohort 3 | Cohort 4 | Cohort 5 | Cohort 6 |
|---|---|---|---|---|---|---|
| Dummy (0) | 0.832 | 0.800 | 0.830 | 0.784 | 0.770 | 0.799 |
| MRI only | 0.886 | 0.780 | 0.726 | 0.797 | 0.594 | 0.775 |
| Cognition only | 0.755 | 0.725 | 0.563 | 0.669 | 0.636 | 0.625 |
| Early fusion | 0.794 | 0.722 | 0.550 | 0.670 | 0.584 | 0.636 |
| Stacking ensemble | 0.787 | 0.769 | 0.535 | 0.660 | 0.528 | 0.608 |
| Residual fusion (α = 1) | 0.792 | 0.719 | 0.567 | 0.670 | 0.615 | 0.619 |
| **CSR-Fusion** | 0.779 | 0.724 | 0.562 | 0.668 | 0.636 | 0.621 |
| CSR, mean only (λ = 0) | 0.783 | 0.722 | 0.562 | 0.668 | 0.629 | 0.621 |
| CSR, variance penalty | 0.767 | 0.725 | 0.563 | 0.669 | 0.636 | 0.625 |
| CSR, RMSE-based objective | 0.775 | 0.725 | 0.563 | 0.669 | 0.636 | 0.625 |
| CSR + α(age) | 0.763 | 0.713 | 0.563 | 0.668 | 0.621 | 0.627 |
| *Oracle α (upper bound)* | 0.755 | 0.719 | 0.566 | 0.668 | 0.615 | 0.621 |

**Table A3.** Root mean squared error (RMSE) in each held-out cohort

| Model | Cohort 1 | Cohort 2 | Cohort 3 | Cohort 4 | Cohort 5 | Cohort 6 |
|---|---|---|---|---|---|---|
| Dummy (0) | 0.990 | 0.989 | 0.996 | 0.997 | 0.991 | 0.992 |
| MRI only | 1.083 | 0.966 | 0.874 | 1.004 | 0.741 | 0.968 |
| Cognition only | 0.878 | 0.860 | 0.708 | 0.838 | 0.774 | 0.787 |
| Early fusion | 0.922 | 0.850 | 0.693 | 0.844 | 0.717 | 0.800 |
| Stacking ensemble | 0.925 | 0.900 | 0.669 | 0.835 | 0.644 | 0.770 |
| Residual fusion (α = 1) | 0.916 | 0.850 | 0.700 | 0.844 | 0.747 | 0.785 |
| **CSR-Fusion** | 0.902 | 0.859 | 0.706 | 0.837 | 0.774 | 0.783 |
| CSR, mean only (λ = 0) | 0.905 | 0.855 | 0.702 | 0.837 | 0.766 | 0.782 |
| CSR, variance penalty | 0.890 | 0.860 | 0.708 | 0.838 | 0.774 | 0.787 |
| CSR, RMSE-based objective | 0.897 | 0.860 | 0.708 | 0.838 | 0.774 | 0.787 |
| CSR + α(age) | 0.885 | 0.846 | 0.698 | 0.841 | 0.758 | 0.787 |
| *Oracle α (upper bound)* | 0.878 | 0.850 | 0.699 | 0.837 | 0.747 | 0.782 |

**Table A4.** Coefficients of the MRI correction model fitted in each outer fold (standardized, residualized volumes)

| Held-out cohort | Left angular gyrus | Left hippocampus | Left IFG | Left IPS | Left MTG | Right hippocampus | Right IPS |
|---|---|---|---|---|---|---|---|
| 1 | −0.035 | −0.082 | 0.099 | −0.050 | 0.110 | 0.059 | −0.002 |
| 2 | −0.053 | −0.073 | 0.060 | −0.037 | 0.104 | 0.031 | 0.004 |
| 3 | −0.073 | −0.053 | 0.101 | −0.029 | 0.068 | 0.037 | 0.013 |
| 4 | −0.059 | −0.023 | 0.101 | −0.073 | 0.103 | −0.046 | 0.052 |
| 5 | −0.063 | −0.050 | 0.073 | −0.031 | 0.084 | 0.034 | 0.009 |
| 6 | −0.051 | −0.072 | 0.067 | 0.000 | 0.112 | 0.006 | −0.002 |

**Table A5.** Weight α selected in each outer fold under each ablation

| Setting | Cohort 1 | Cohort 2 | Cohort 3 | Cohort 4 | Cohort 5 | Cohort 6 |
|---|---|---|---|---|---|---|
| Primary | 0.69 | 0.08 | 0.12 | 0.24 | 0.00 | 0.34 |
| Second stage: Random Forest | 1.00 | 0.72 | 0.00 | 0.25 | 0.00 | 0.49 |
| MRI not residualized | 0.71 | 0.00 | 0.00 | 0.01 | 0.00 | 0.13 |
| ADHD indicator added | 0.71 | 0.23 | 0.20 | 0.28 | 0.12 | 0.37 |
| Number comparison removed | 0.67 | 0.12 | 0.10 | 0.16 | 0.00 | 0.33 |
| λ = 0.5 | 0.73 | 0.19 | 0.22 | 0.31 | 0.10 | 0.43 |
| λ = 2 | 0.63 | 0.00 | 0.00 | 0.12 | 0.00 | 0.19 |

**Negative controls.** In the conditional permutation test, the null distribution of the mean ΔR² had a mean of −0.0105 and a 95th percentile of 0.0029 for residual fusion with α = 1, and a mean of −0.0006 and a 95th percentile of 0.0017 for CSR-Fusion. With Gaussian noise in place of the regional volumes, CSR-Fusion changed R² by −0.0008 on average (range −0.0082 to 0.0055) and selected α = 0 in 67% of outer folds.

## Declarations

**Funding.** This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors.

**Competing interests.** The authors declare no competing interests.

**Ethics approval and consent.** This study is a secondary analysis of publicly available, de-identified data released under a CC BY 4.0 licence; no new data were collected. Ethics approval and consent procedures of the original studies are described in the original publication [3].

**Data availability.** The data are available on Zenodo (https://doi.org/10.5281/zenodo.7866555); raw images for four cohorts are available on OpenNeuro (ds001486, ds001894, ds002886, ds002424).

**Code availability.** Analysis code, results and figures are available at https://github.com/EmirhanSelcen/child-brain-hybrid.

**Author contributions.** Emirhan Selçen: data curation, image quality control and feature extraction, baseline models. Fatih Çatalçam: conceptualization of CSR-Fusion, methodology, software, formal analysis, visualization, writing – original draft. İrem Kılıçtaş: investigation (literature review), writing – review and editing. All authors reviewed and approved the final manuscript.

## References

1. Peters, L., & De Smedt, B. (2018). Arithmetic in the developing brain: A review of brain imaging studies. *Developmental Cognitive Neuroscience*, 30, 265–279. https://doi.org/10.1016/j.dcn.2017.05.002
2. Vogel, S. E., & De Smedt, B. (2021). Developmental brain dynamics of numerical and arithmetic abilities. *npj Science of Learning*, 6, 22. https://doi.org/10.1038/s41539-021-00099-3
3. Viesel-Nordmeyer, N., & Prado, J. (2023). Arithmetic skills are associated with left fronto-temporal gray matter volume in 536 children and adolescents. *npj Science of Learning*, 8, 56. https://doi.org/10.1038/s41539-023-00201-x
4. Nakai, T., Tirou, C., & Prado, J. (2024). From brain to education through machine learning: Predicting literacy and numeracy skills from neuroimaging data. *Imaging Neuroscience*, 2, 1–24. https://doi.org/10.1162/imag_a_00219
5. Ataş, P. K. (2024). Evaluate student achievement by classifying brain structure and its functionality with novel hybrid method. *Neural Computing and Applications*, 36(7), 3357–3368. https://doi.org/10.1007/s00521-023-09031-9
6. Zhang, D., Xie, Y., Wang, L., & Zhou, K. (2024). Structural and transcriptional signatures of arithmetic abilities in children. *npj Science of Learning*, 9, 58. https://doi.org/10.1038/s41539-024-00270-6
7. Li, Z., Fang, H., Fan, W., Wu, J., Cui, J., Li, B.-M., & Wang, C. (2024). Brain markers of subtraction and multiplication skills in childhood: Task-based functional connectivity and individualized structural similarity. *Cerebral Cortex*, 34(9), bhae374. https://doi.org/10.1093/cercor/bhae374
8. Öztekin, I., Finlayson, M. A., Graziano, P. A., & Dick, A. S. (2021). Is there any incremental benefit to conducting neuroimaging and neurocognitive assessments in the diagnosis of ADHD in young children? A machine learning investigation. *Developmental Cognitive Neuroscience*, 49, 100966. https://doi.org/10.1016/j.dcn.2021.100966
9. Astle, D. E., Bathelt, J., the CALM team, & Holmes, J. (2019). Remapping the cognitive and neural profiles of children who struggle at school. *Developmental Science*, 22(1), e12747. https://doi.org/10.1111/desc.12747
10. Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259. https://doi.org/10.1016/S0893-6080(05)80023-1
11. Breiman, L. (1996). Stacked regressions. *Machine Learning*, 24(1), 49–64. https://doi.org/10.1007/BF00117832
12. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
13. Copas, J. B. (1983). Regression, prediction and shrinkage. *Journal of the Royal Statistical Society: Series B*, 45(3), 311–335. https://doi.org/10.1111/j.2517-6161.1983.tb01258.x
14. Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68. https://doi.org/10.1111/ectj.12097
15. Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). Distributionally robust neural networks for group shifts: On the importance of regularization for worst-case generalization. *International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1911.08731
16. Krueger, D., Caballero, E., Jacobsen, J.-H., Zhang, A., Binas, J., Zhang, D., Le Priol, R., & Courville, A. (2021). Out-of-distribution generalization via risk extrapolation (REx). *Proceedings of the 38th International Conference on Machine Learning (ICML)*. https://doi.org/10.48550/arXiv.2003.00688
17. Fortin, J.-P., Cullen, N., Sheline, Y. I., Taylor, W. D., Aselcioglu, I., Cook, P. A., et al. (2018). Harmonization of cortical thickness measurements across scanners and sites. *NeuroImage*, 167, 104–120. https://doi.org/10.1016/j.neuroimage.2017.11.024
18. Griffin, B., Gohil, C., Woolrich, M. W., Smith, S. M., & Vidaurre, D. (2026). The role of age in the relationship between brain structure and cognition: Moderator or confound? *Cerebral Cortex*, 36(3), bhag024. https://doi.org/10.1093/cercor/bhag024
19. Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91. https://doi.org/10.1186/1471-2105-7-91
20. Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107.
21. DerSimonian, R., & Laird, N. (1986). Meta-analysis in clinical trials. *Controlled Clinical Trials*, 7(3), 177–188. https://doi.org/10.1016/0197-2456(86)90046-2
