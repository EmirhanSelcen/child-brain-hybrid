"""CSR-Fusion: Cross-Set Stability-Calibrated Residual Fusion.

    prediction = f_c(cognition) + alpha * f_m(MRI)

- f_c: Ridge + Random Forest average on age, sex and four cognitive z-scores.
- f_m: Ridge on the seven image-derived ROI grey-matter volumes, residualized
  for age, sex and TIV, trained on the leave-one-set-out residuals of f_c.
- alpha in [0, 1]: chosen in an inner leave-one-set-out loop by the
  harm-averse objective  mean(D) + LAMBDA * mean(max(D, 0)),  where
  D_j(alpha) = MSE_j(alpha) / MSE_j(0) - 1 is the relative change in error the
  MRI correction causes on inner held-out set j.

Validation is fully nested: outer leave-one-set-out for evaluation, inner
leave-one-set-out for alpha, and an inner-inner leave-one-set-out that builds
the residual targets, so no set contributes labels to residuals used to
evaluate it. Set is never a predictor.

Everything in PRIMARY and the variant list was fixed before running this file.
The dataset itself had been inspected in an earlier exploratory pilot
(src/page_pilot.py), so results remain exploratory, not confirmatory.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from train_models import GROUP, REPORTS, ROOT, SEED, TARGET, regression_models

DATA = ROOT / "data" / "processed" / "participants_with_image_roi_features.csv"
OUTPUT = REPORTS / "csr_fusion"

ROIS = ["left_AG", "left_hipp", "left_IFG", "left_IPS", "left_MTG", "right_hipp", "right_IPS"]
GMV = [f"GMV_{roi}" for roi in ROIS]
COGNITIVE = ["Zreading", "Zcomparison", "ZMatrix", "ZVocabulary"]

ALPHA_GRID = np.round(np.linspace(0.0, 1.0, 101), 2)
AGE_GATE_GRID = [(a, b) for a in np.round(np.arange(0.0, 1.0001, 0.05), 2) for b in np.round(np.arange(-0.5, 0.5001, 0.05), 2)]
AGE_CENTER, AGE_SCALE = 11.0, 2.0  # fixed a priori from the 7.5-15 y design range, not from data
EQUIVALENCE_MARGIN = 0.01  # Delta R2
N_BOOT = 2000
N_PERMUTATIONS = 1000
N_NOISE = 100


@dataclass(frozen=True)
class Config:
    cognitive: tuple[str, ...] = tuple(COGNITIVE)
    use_adhd: bool = False
    residualize_mri: bool = True
    stage2: str = "ridge"
    objective: str = "harm_averse"
    penalty: float = 1.0

    @property
    def numeric(self) -> list[str]:
        return [*self.cognitive, "Age"]

    @property
    def categorical(self) -> list[str]:
        return ["Sex", "ADHD"] if self.use_adhd else ["Sex"]


PRIMARY = Config()

# name -> (objective, penalty, age-dependent alpha)
CSR_VARIANTS = {
    "csr_fusion": ("harm_averse", 1.0, False),
    "csr_mean_only": ("mean_only", 0.0, False),
    "csr_vrex": ("vrex", 1.0, False),
    "csr_original_objective": ("rmse_mean_sd", 1.0, False),
    "csr_age": ("harm_averse", 1.0, True),
}

ABLATIONS = {
    "stage2_random_forest": replace(PRIMARY, stage2="forest"),
    "mri_not_residualized": replace(PRIMARY, residualize_mri=False),
    "with_adhd": replace(PRIMARY, use_adhd=True),
    "without_zcomparison": replace(PRIMARY, cognitive=("Zreading", "ZMatrix", "ZVocabulary")),
    "penalty_0.5": replace(PRIMARY, penalty=0.5),
    "penalty_2": replace(PRIMARY, penalty=2.0),
}


def load_data() -> tuple[pd.DataFrame, dict[str, float]]:
    """Use our image-derived ROI means as the MRI features; keep agreement with the published values."""
    df = pd.read_csv(DATA)
    agreement = {
        roi: round(float(np.corrcoef(df[f"GMV_{roi}"], df[f"image_GMV_{roi}"])[0, 1]), 6) for roi in ROIS
    }
    for roi in ROIS:
        df[f"GMV_{roi}"] = df[f"image_GMV_{roi}"]
    return df, agreement


def averaging_regressor(numeric: list[str], categorical: list[str]) -> VotingRegressor:
    def pipe(model: object) -> Pipeline:
        transformers = [("numeric", StandardScaler(), numeric)]
        if categorical:
            transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
        return Pipeline([("preprocess", ColumnTransformer(transformers)), ("model", model)])

    forest = RandomForestRegressor(
        n_estimators=300, min_samples_leaf=4, max_features="sqrt", random_state=SEED, n_jobs=-1
    )
    return VotingRegressor([("ridge", pipe(Ridge(alpha=1.0))), ("forest", pipe(forest))])


class CognitionCache:
    """Cognition model fitted once per subset of training sets; predictions kept for every child."""

    def __init__(self, df: pd.DataFrame, y: np.ndarray, groups: np.ndarray, config: Config) -> None:
        self.X = df[config.numeric + config.categorical]
        self.y, self.groups, self.config = y, groups, config
        self._store: dict[frozenset, np.ndarray] = {}

    def predict(self, train_sets: frozenset) -> np.ndarray:
        if train_sets not in self._store:
            rows = np.isin(self.groups, list(train_sets))
            model = averaging_regressor(self.config.numeric, self.config.categorical)
            self._store[train_sets] = model.fit(self.X.loc[rows], self.y[rows]).predict(self.X)
        return self._store[train_sets]

    def oof(self, sets: frozenset) -> np.ndarray:
        """Leave-one-set-out predictions for the children of `sets` (NaN elsewhere)."""
        out = np.full(len(self.y), np.nan)
        for held_out in sets:
            rows = self.groups == held_out
            out[rows] = self.predict(sets - {held_out})[rows]
        return out


def mri_matrices(df: pd.DataFrame, config: Config) -> tuple[np.ndarray, np.ndarray]:
    """MRI features and the covariates they are residualized on inside each fold."""
    covariates = np.column_stack([df["Age"], (df["Sex"] == "male").astype(float), df["TIV"]])
    if config.residualize_mri:
        return df[GMV].to_numpy(float), covariates
    return df[GMV + ["TIV"]].to_numpy(float), np.empty((len(df), 0))


class MriCorrection:
    def __init__(self, stage2: str) -> None:
        self.stage2 = stage2

    def _design(self, M: np.ndarray, C: np.ndarray) -> np.ndarray:
        if C.shape[1] == 0:
            return M
        return M - np.column_stack([np.ones(len(C)), C]) @ self.beta

    def fit(self, M: np.ndarray, C: np.ndarray, residual: np.ndarray) -> MriCorrection:
        if C.shape[1]:
            self.beta = np.linalg.lstsq(np.column_stack([np.ones(len(C)), C]), M, rcond=None)[0]
        self.scaler = StandardScaler().fit(self._design(M, C))
        if self.stage2 == "ridge":
            self.model = Ridge(alpha=10.0)
        else:
            self.model = RandomForestRegressor(
                n_estimators=300, min_samples_leaf=10, max_features="sqrt", random_state=SEED, n_jobs=-1
            )
        self.model.fit(self.scaler.transform(self._design(M, C)), residual)
        return self

    def predict(self, M: np.ndarray, C: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(self._design(M, C)))


def age_z(age: np.ndarray) -> np.ndarray:
    return (age - AGE_CENTER) / AGE_SCALE


def alpha_matrix(age: np.ndarray, candidates: list[tuple[float, float]]) -> np.ndarray:
    """Per-child alpha for every candidate (a, b): clip(a + b * age_z, 0, 1); b = 0 is a scalar alpha."""
    a = np.array([c[0] for c in candidates])
    b = np.array([c[1] for c in candidates])
    return np.clip(a[None, :] + b[None, :] * age_z(age)[:, None], 0.0, 1.0)


def error_curves(folds: list[dict[str, np.ndarray]], candidates: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Relative change in MSE (D) and RMSE for every inner held-out set x candidate."""
    deltas, rmses = [], []
    for fold in folds:
        residual = (fold["y"] - fold["cog"])[:, None]
        mse = np.mean((residual - alpha_matrix(fold["age"], candidates) * fold["mri"][:, None]) ** 2, axis=0)
        deltas.append(mse / np.mean(residual**2) - 1.0)
        rmses.append(np.sqrt(mse))
    return np.array(deltas), np.array(rmses)


def objective_values(name: str, penalty: float, deltas: np.ndarray, rmses: np.ndarray) -> np.ndarray:
    if name == "harm_averse":
        return deltas.mean(axis=0) + penalty * np.maximum(deltas, 0.0).mean(axis=0)
    if name == "mean_only":
        return deltas.mean(axis=0)
    if name == "vrex":
        return deltas.mean(axis=0) + penalty * deltas.std(axis=0)
    if name == "rmse_mean_sd":
        return rmses.mean(axis=0) + penalty * rmses.std(axis=0)
    raise ValueError(name)


def candidates_for(age_dependent: bool) -> list[tuple[float, float]]:
    # Ascending scalar grid: argmin ties resolve to the smallest (most conservative) alpha.
    return AGE_GATE_GRID if age_dependent else [(float(a), 0.0) for a in ALPHA_GRID]


def run_csr(
    cache: CognitionCache,
    M: np.ndarray,
    C: np.ndarray,
    age: np.ndarray,
    config: Config,
    variants: dict[str, tuple[str, float, bool]],
) -> tuple[dict[str, np.ndarray], dict[str, dict[int, list[float]]], dict[int, list[float]]]:
    """Outer leave-one-set-out. Returns predictions, chosen alpha per fold and the primary inner D curve."""
    y, groups = cache.y, cache.groups
    sets = frozenset(np.unique(groups).tolist())
    predictions = {name: np.zeros(len(y)) for name in ["cognition_only", "residual_alpha1", "oracle_alpha", *variants]}
    chosen: dict[str, dict[int, list[float]]] = {name: {} for name in [*variants, "oracle_alpha"]}
    inner_curves: dict[int, list[float]] = {}

    for outer in sorted(sets):
        train_sets = sets - {outer}
        test = groups == outer

        inner_folds = []
        for inner in sorted(train_sets):
            fit_sets = train_sets - {inner}
            fit_rows, held = np.isin(groups, list(fit_sets)), groups == inner
            residual = y - cache.oof(fit_sets)
            correction = MriCorrection(config.stage2).fit(M[fit_rows], C[fit_rows], residual[fit_rows])
            inner_folds.append(
                {
                    "y": y[held],
                    "cog": cache.predict(fit_sets)[held],
                    "mri": correction.predict(M[held], C[held]),
                    "age": age[held],
                }
            )

        train_rows = np.isin(groups, list(train_sets))
        residual = y - cache.oof(train_sets)
        correction = MriCorrection(config.stage2).fit(M[train_rows], C[train_rows], residual[train_rows])
        cog, mri = cache.predict(train_sets)[test], correction.predict(M[test], C[test])
        predictions["cognition_only"][test] = cog
        predictions["residual_alpha1"][test] = cog + mri

        for name, (objective, penalty, age_dependent) in variants.items():
            candidates = candidates_for(age_dependent)
            deltas, rmses = error_curves(inner_folds, candidates)
            if name == "csr_fusion":
                penalty = config.penalty
                inner_curves[int(outer)] = objective_values(objective, penalty, deltas, rmses).round(6).tolist()
            best = candidates[int(np.argmin(objective_values(objective, penalty, deltas, rmses)))]
            chosen[name][int(outer)] = [float(best[0]), float(best[1])]
            predictions[name][test] = cog + alpha_matrix(age[test], [best])[:, 0] * mri

        oracle_mse = [np.mean((y[test] - cog - a * mri) ** 2) for a in ALPHA_GRID]
        oracle = float(ALPHA_GRID[int(np.argmin(oracle_mse))])
        chosen["oracle_alpha"][int(outer)] = [oracle, 0.0]
        predictions["oracle_alpha"][test] = cog + oracle * mri

    return predictions, chosen, inner_curves


def run_baselines(df: pd.DataFrame, y: np.ndarray, groups: np.ndarray, config: Config) -> dict[str, np.ndarray]:
    mri_features = GMV + ["TIV"]
    models = {
        "mri_only": (averaging_regressor(mri_features, []), mri_features),
        "early_fusion": (
            averaging_regressor(config.numeric + mri_features, config.categorical),
            config.numeric + mri_features + config.categorical,
        ),
        "baseline_stacking": (regression_models()["hybrid_stacking"], None),
    }
    predictions = {"dummy_zero": np.zeros(len(y)), **{name: np.zeros(len(y)) for name in models}}
    for outer in np.unique(groups):
        train, test = groups != outer, groups == outer
        for name, (model, features) in models.items():
            X = df if features is None else df[features]
            predictions[name][test] = clone(model).fit(X.loc[train], y[train]).predict(X.loc[test])
    return predictions


def per_set_metrics(predictions: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    rows = []
    for name, pred in predictions.items():
        for set_id in np.unique(groups):
            mask = groups == set_id
            rows.append(
                {
                    "model": name,
                    "set": int(set_id),
                    "n": int(mask.sum()),
                    "mae": mean_absolute_error(y[mask], pred[mask]),
                    "rmse": mean_squared_error(y[mask], pred[mask]) ** 0.5,
                    "r2": r2_score(y[mask], pred[mask]),
                }
            )
    return pd.DataFrame(rows)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby("model")
        .agg(
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            r2_mean=("r2", "mean"),
            r2_sd=("r2", "std"),
            r2_worst=("r2", "min"),
        )
        .round(4)
        .sort_values("r2_mean", ascending=False)
    )


def mean_delta_r2(candidate: np.ndarray, reference: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    return float(
        np.mean([r2_score(y[groups == s], candidate[groups == s]) - r2_score(y[groups == s], reference[groups == s]) for s in np.unique(groups)])
    )


def compare(
    candidate: np.ndarray, reference: np.ndarray, y: np.ndarray, groups: np.ndarray, rng: np.random.Generator
) -> dict[str, object]:
    """Per-set Delta R2, set-cluster bootstrap, random-effects meta-analysis, Wilcoxon and TOST."""
    sets = np.unique(groups)
    index = {s: np.flatnonzero(groups == s) for s in sets}

    def delta(rows: np.ndarray) -> float:
        return r2_score(y[rows], candidate[rows]) - r2_score(y[rows], reference[rows])

    per_set = np.array([delta(index[s]) for s in sets])

    boot_mean, boot_mse = [], []
    for _ in range(N_BOOT):
        sampled = [rng.choice(index[s], len(index[s])) for s in rng.choice(sets, len(sets))]
        boot_mean.append(np.mean([delta(rows) for rows in sampled]))
        rows = np.concatenate(sampled)
        boot_mse.append(np.mean((y[rows] - reference[rows]) ** 2 - (y[rows] - candidate[rows]) ** 2))

    within_var = np.array([np.var([delta(rng.choice(index[s], len(index[s]))) for _ in range(500)], ddof=1) for s in sets])
    # A set where both models predict identically (alpha = 0) has an exact zero difference and
    # zero variance; it would take infinite weight, so it is left out of the meta-analysis.
    informative = within_var > 0
    effects, variances = per_set[informative], within_var[informative]
    weights = 1.0 / variances
    fixed = np.sum(weights * effects) / weights.sum()
    q = float(np.sum(weights * (effects - fixed) ** 2))
    tau2 = max(0.0, (q - (len(effects) - 1)) / (weights.sum() - np.sum(weights**2) / weights.sum()))
    random_weights = 1.0 / (variances + tau2)
    pooled = float(np.sum(random_weights * effects) / random_weights.sum())
    pooled_se = float(np.sqrt(1.0 / random_weights.sum()))

    ci90 = np.percentile(boot_mean, [5, 95])
    differences_exist = np.any(per_set != 0)
    return {
        "delta_r2_per_set": dict(zip(sets.astype(int).tolist(), per_set.round(4).tolist())),
        "mean_delta_r2": round(float(per_set.mean()), 4),
        "sets_improved": int((per_set > 0).sum()),
        "bootstrap_ci95_mean_delta_r2": np.percentile(boot_mean, [2.5, 97.5]).round(4).tolist(),
        "bootstrap_ci95_mse_reduction": np.percentile(boot_mse, [2.5, 97.5]).round(5).tolist(),
        "meta_random_effects_delta_r2": round(pooled, 4),
        "meta_ci95": [round(pooled - 1.96 * pooled_se, 4), round(pooled + 1.96 * pooled_se, 4)],
        "meta_tau2": round(tau2, 6),
        "meta_i2": round(max(0.0, (q - (len(effects) - 1)) / q) if q > 0 else 0.0, 3),
        "meta_sets_excluded_identical": sets[~informative].astype(int).tolist(),
        "wilcoxon_p_6_sets": round(float(wilcoxon(per_set).pvalue), 4) if differences_exist else 1.0,
        "tost_ci90": ci90.round(4).tolist(),
        "equivalent_within_margin": bool(ci90[0] > -EQUIVALENCE_MARGIN and ci90[1] < EQUIVALENCE_MARGIN),
    }


def permutation_test(
    cache: CognitionCache,
    M: np.ndarray,
    C: np.ndarray,
    age: np.ndarray,
    config: Config,
    observed: dict[str, float],
    rng: np.random.Generator,
) -> dict[str, object]:
    """Permute MRI rows within set (cognition and labels fixed) and rerun the full nested pipeline."""
    y, groups = cache.y, cache.groups
    variants = {"csr_fusion": CSR_VARIANTS["csr_fusion"]}
    null: dict[str, list[float]] = {"csr_fusion": [], "residual_alpha1": []}
    for _ in range(N_PERMUTATIONS):
        order = np.arange(len(y))
        for s in np.unique(groups):
            rows = np.flatnonzero(groups == s)
            order[rows] = rng.permutation(rows)
        predictions, _, _ = run_csr(cache, M[order], C[order], age, config, variants)
        for name in null:
            null[name].append(mean_delta_r2(predictions[name], predictions["cognition_only"], y, groups))
    return {
        name: {
            "observed_mean_delta_r2": round(observed[name], 4),
            "null_mean": round(float(np.mean(values)), 4),
            "null_95th_percentile": round(float(np.percentile(values, 95)), 4),
            "p_value_one_sided": round((1 + int(np.sum(np.array(values) >= observed[name]))) / (len(values) + 1), 4),
            "null_values": np.round(values, 5).tolist(),
        }
        for name, values in null.items()
    }


def noise_control(
    cache: CognitionCache, age: np.ndarray, config: Config, C: np.ndarray, rng: np.random.Generator
) -> dict[str, object]:
    """Replace the seven ROI volumes with Gaussian noise of the same shape."""
    variants = {"csr_fusion": CSR_VARIANTS["csr_fusion"]}
    deltas, alphas = [], []
    for _ in range(N_NOISE):
        noise = rng.standard_normal((len(age), len(GMV)))
        predictions, chosen, _ = run_csr(cache, noise, C, age, config, variants)
        deltas.append(mean_delta_r2(predictions["csr_fusion"], predictions["cognition_only"], cache.y, cache.groups))
        alphas.extend(v[0] for v in chosen["csr_fusion"].values())
    return {
        "mean_delta_r2": round(float(np.mean(deltas)), 4),
        "delta_r2_range": [round(float(np.min(deltas)), 4), round(float(np.max(deltas)), 4)],
        "share_of_folds_alpha_zero": round(float(np.mean(np.array(alphas) == 0.0)), 3),
    }


def run_config(df: pd.DataFrame, y: np.ndarray, config: Config, variants: dict) -> tuple:
    groups = df[GROUP].to_numpy()
    cache = CognitionCache(df, y, groups, config)
    M, C = mri_matrices(df, config)
    age = df["Age"].to_numpy(float)
    predictions, chosen, curves = run_csr(cache, M, C, age, config, variants)
    return cache, M, C, age, predictions, chosen, curves


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shuffle-target", action="store_true", help="leakage check: permute target within sets")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    df, agreement = load_data()
    groups = df[GROUP].to_numpy()
    y = df[TARGET].to_numpy(float)
    output = OUTPUT
    if args.shuffle_target:
        y = pd.Series(y).groupby(groups).transform(lambda s: rng.permutation(s.to_numpy())).to_numpy()
        output = OUTPUT / "shuffled_target_check"
    output.mkdir(parents=True, exist_ok=True)

    cache, M, C, age, predictions, chosen, curves = run_config(df, y, PRIMARY, CSR_VARIANTS)
    predictions.update(run_baselines(df, y, groups, PRIMARY))
    metrics = per_set_metrics(predictions, y, groups)
    summary = summarize(metrics)
    print(summary.to_string(), flush=True)

    report: dict[str, object] = {
        "status": "exploratory; analysis plan fixed in code before this run",
        "shuffled_target": args.shuffle_target,
        "n_children": int(len(y)),
        "image_vs_published_gmv_correlation": agreement,
        "primary_config": PRIMARY.__dict__,
        "summary": summary.reset_index().to_dict(orient="records"),
        "chosen_alpha_per_held_out_set": chosen,
        "primary_inner_objective_curve": {"alpha_grid": ALPHA_GRID.tolist(), "per_held_out_set": curves},
    }

    if not args.shuffle_target:
        pairs = [
            ("csr_fusion", "cognition_only"),
            ("residual_alpha1", "cognition_only"),
            ("csr_fusion", "baseline_stacking"),
            ("csr_fusion", "early_fusion"),
            ("csr_age", "csr_fusion"),
            ("csr_fusion", "csr_mean_only"),
        ]
        report["comparisons"] = {
            f"{a}_vs_{b}": compare(predictions[a], predictions[b], y, groups, rng) for a, b in pairs
        }
        print("comparisons done", flush=True)

        observed = {
            name: mean_delta_r2(predictions[name], predictions["cognition_only"], y, groups)
            for name in ["csr_fusion", "residual_alpha1"]
        }
        report["permutation_test"] = permutation_test(cache, M, C, age, PRIMARY, observed, rng)
        print("permutation test done", flush=True)
        report["noise_control"] = noise_control(cache, age, PRIMARY, C, rng)
        print("noise control done", flush=True)

        ablations = {}
        for name, config in ABLATIONS.items():
            _, _, _, _, ablation_predictions, ablation_chosen, _ = run_config(
                df, y, config, {"csr_fusion": CSR_VARIANTS["csr_fusion"]}
            )
            ablation_summary = summarize(per_set_metrics(ablation_predictions, y, groups))
            ablations[name] = {
                "csr_fusion_r2_mean": float(ablation_summary.loc["csr_fusion", "r2_mean"]),
                "csr_fusion_r2_worst": float(ablation_summary.loc["csr_fusion", "r2_worst"]),
                "cognition_only_r2_mean": float(ablation_summary.loc["cognition_only", "r2_mean"]),
                "residual_alpha1_r2_mean": float(ablation_summary.loc["residual_alpha1", "r2_mean"]),
                "mean_delta_r2_csr_vs_cognition": round(
                    mean_delta_r2(ablation_predictions["csr_fusion"], ablation_predictions["cognition_only"], y, groups), 4
                ),
                "chosen_alpha": {k: v[0] for k, v in ablation_chosen["csr_fusion"].items()},
            }
            print(f"ablation done: {name}", flush=True)
        report["ablations"] = ablations

    metrics.to_csv(output / "per_set_metrics.csv", index=False)
    pd.DataFrame({"Participant_ID": df["Participant_ID"], "Set": groups, "Age": age, "y": y, **predictions}).to_csv(
        output / "predictions.csv", index=False
    )
    (output / "csr_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k in ("chosen_alpha_per_held_out_set", "comparisons", "noise_control", "ablations")}, indent=1)[:6000])
    if "permutation_test" in report:
        for name, result in report["permutation_test"].items():
            print(name, {k: v for k, v in result.items() if k != "null_values"})


if __name__ == "__main__":
    main()
