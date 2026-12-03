"""Exploratory pilot of PAGE (Phenotype- and Age-Gated hybrid Ensemble).

PAGE = cognition expert + MRI residual expert, mixed per child by a gate:

    prediction = c(x_cog) + g(z) * m(x_mri)

- c: Ridge + Random Forest average on cognitive/demographic features.
- m: Ridge + Random Forest average on ROI GMV + TIV, trained on the
  out-of-fold residuals of c.
- g: logistic gate on soft cognitive-profile clusters (Gaussian mixture on the
  four cognitive z-scores, arithmetic excluded) and age.

Everything is fitted inside the training sets of each leave-one-set-out fold.
Gate inputs come from inner leave-one-set-out predictions. Known second-order
leak: residual targets for the MRI expert come from c models that saw the inner
held-out set's labels; this is the usual stacking approximation.

The design was chosen after inspecting this dataset, so results are
exploratory, not confirmatory. See docs/novel-method-brainstorm.md.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, mean_squared_error, r2_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from train_models import DATA, GROUP, REPORTS, SEED, TARGET, arithmetic_class, regression_models

COGNITIVE = ["Zreading", "Zcomparison", "ZMatrix", "ZVocabulary"]
COG_NUMERIC = COGNITIVE + ["Age"]
COG_CATEGORICAL = ["Sex", "ADHD"]
MRI_NUMERIC = [
    "GMV_left_AG",
    "GMV_left_hipp",
    "GMV_left_IFG",
    "GMV_left_IPS",
    "GMV_left_MTG",
    "GMV_right_hipp",
    "GMV_right_IPS",
    "TIV",
    "Age",
]
CLUSTER_RANGE = (2, 3, 4)
# Chosen per outer fold by leave-one-inner-set-out on the gate alone.
GATE_PENALTIES = (1e-5, 1e-4, 1e-3, 1e-2)
# Without evidence the gate shrinks toward "MRI mostly off", not toward 0.5.
GATE_PRIOR_OPEN = 0.05
OUTPUT = REPORTS / "page_pilot"

# Gate inputs per method: which columns of [cluster posteriors, age] the gate sees.
GATED_METHODS = {
    "residual_constant_gate": (False, False),
    "gate_age_only": (False, True),
    "gate_cluster_only": (True, False),
    "page": (True, True),
}


def preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    transformers = [("numeric", StandardScaler(), numeric)]
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    return ColumnTransformer(transformers)


def expert(numeric: list[str], categorical: list[str], alpha: float, min_leaf: int) -> VotingRegressor:
    def pipe(model: object) -> Pipeline:
        return Pipeline([("preprocess", preprocessor(numeric, categorical)), ("model", model)])

    forest = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=min_leaf,
        max_features="sqrt",
        random_state=SEED,
        n_jobs=-1,
    )
    return VotingRegressor([("ridge", pipe(Ridge(alpha=alpha))), ("forest", pipe(forest))])


def cognition_expert() -> VotingRegressor:
    return expert(COG_NUMERIC, COG_CATEGORICAL, alpha=1.0, min_leaf=4)


def mri_expert() -> VotingRegressor:
    # Stronger shrinkage: residual signal is small and easy to overfit.
    return expert(MRI_NUMERIC, [], alpha=10.0, min_leaf=10)


def fit_profile_clusters(X: pd.DataFrame) -> tuple[StandardScaler, GaussianMixture]:
    scaler = StandardScaler().fit(X[COGNITIVE])
    Z = scaler.transform(X[COGNITIVE])
    candidates = [
        GaussianMixture(k, covariance_type="full", n_init=5, random_state=SEED).fit(Z)
        for k in CLUSTER_RANGE
    ]
    best = min(candidates, key=lambda gmm: gmm.bic(Z))
    return scaler, best


def gate_design(
    posteriors: np.ndarray, age: np.ndarray, use_clusters: bool, use_age: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Gate design matrix and its prior; level columns (intercept or posteriors) sum to 1."""
    level = posteriors if use_clusters else np.ones((len(age), 1))
    prior = np.full(level.shape[1], np.log(GATE_PRIOR_OPEN / (1 - GATE_PRIOR_OPEN)))
    if not use_age:
        return level, prior
    return np.hstack([level, age.reshape(-1, 1)]), np.append(prior, 0.0)


def sigmoid(v: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-v))


def fit_gate(
    design: tuple[np.ndarray, np.ndarray], residual: np.ndarray, mri_pred: np.ndarray, penalty: float
) -> np.ndarray:
    matrix, prior = design

    def loss(theta: np.ndarray) -> float:
        g = sigmoid(matrix @ theta)
        shift = theta - prior
        return float(np.mean((residual - g * mri_pred) ** 2) + penalty * shift @ shift)

    return minimize(loss, prior, method="L-BFGS-B").x


def select_gate_penalty(
    design: tuple[np.ndarray, np.ndarray], residual: np.ndarray, mri_pred: np.ndarray, groups: np.ndarray
) -> float:
    """Leave-one-inner-set-out choice of the gate penalty (experts' OOF predictions stay fixed)."""
    matrix, prior = design

    def held_out_loss(penalty: float) -> float:
        losses = []
        for set_id in np.unique(groups):
            train, test = groups != set_id, groups == set_id
            theta = fit_gate((matrix[train], prior), residual[train], mri_pred[train], penalty)
            g = sigmoid(matrix[test] @ theta)
            losses.append(np.mean((residual[test] - g * mri_pred[test]) ** 2))
        return float(np.mean(losses))

    return min(GATE_PENALTIES, key=held_out_loss)


class PageFold:
    """Fits every PAGE component on the training sets of one outer fold."""

    def __init__(self, X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> None:
        inner = GroupKFold(n_splits=groups.nunique())
        cog_oof = cross_val_predict(cognition_expert(), X, y, groups=groups, cv=inner)
        residual = y.to_numpy() - cog_oof
        mri_oof = cross_val_predict(mri_expert(), X, residual, groups=groups, cv=inner)

        self.cognition = cognition_expert().fit(X, y)
        self.mri = mri_expert().fit(X, residual)
        self.scaler, self.gmm = fit_profile_clusters(X)
        self.age_mean, self.age_std = X["Age"].mean(), X["Age"].std()

        posteriors, age = self._gate_inputs(X)
        self.gates, self.penalties = {}, {}
        for name, inputs in GATED_METHODS.items():
            design = gate_design(posteriors, age, *inputs)
            penalty = select_gate_penalty(design, residual, mri_oof, groups.to_numpy())
            self.gates[name] = fit_gate(design, residual, mri_oof, penalty)
            self.penalties[name] = penalty

    def _gate_inputs(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        posteriors = self.gmm.predict_proba(self.scaler.transform(X[COGNITIVE]))
        age = ((X["Age"] - self.age_mean) / self.age_std).to_numpy()
        return posteriors, age

    def clusters(self, X: pd.DataFrame) -> np.ndarray:
        return self.gmm.predict(self.scaler.transform(X[COGNITIVE]))

    def predict(self, X: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        cog = self.cognition.predict(X)
        mri = self.mri.predict(X)
        posteriors, age = self._gate_inputs(X)
        predictions = {"cognition_only": cog, "residual_full": cog + mri}
        gate_values = {}
        for name, inputs in GATED_METHODS.items():
            g = sigmoid(gate_design(posteriors, age, *inputs)[0] @ self.gates[name])
            predictions[name] = cog + g * mri
            gate_values[name] = g
        return predictions, gate_values


def run_loso(df: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    groups = df[GROUP]
    baseline_features = COG_NUMERIC + COG_CATEGORICAL + [c for c in MRI_NUMERIC if c != "Age"]
    baselines = {
        "baseline_hybrid_stacking": (regression_models()["hybrid_stacking"], baseline_features),
        "early_fusion": (expert(COG_NUMERIC + MRI_NUMERIC[:-1], COG_CATEGORICAL, 1.0, 4), baseline_features),
    }

    predictions = {name: np.zeros(len(df)) for name in ["cognition_only", "residual_full", *GATED_METHODS, *baselines]}
    gate_rows: list[pd.DataFrame] = []
    cluster_assignments: list[np.ndarray] = []
    chosen_k: dict[int, int] = {}
    chosen_penalty: dict[int, dict[str, float]] = {}

    for train_idx, test_idx in GroupKFold(n_splits=groups.nunique()).split(df, y, groups):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        held_out = int(groups.iloc[test_idx].iloc[0])

        fold = PageFold(train, y.iloc[train_idx], groups.iloc[train_idx])
        fold_predictions, gate_values = fold.predict(test)
        for name, values in fold_predictions.items():
            predictions[name][test_idx] = values
        for name, (model, features) in baselines.items():
            predictions[name][test_idx] = clone(model).fit(train[features], y.iloc[train_idx]).predict(test[features])

        chosen_k[held_out] = int(fold.gmm.n_components)
        chosen_penalty[held_out] = fold.penalties
        cluster_assignments.append(fold.clusters(df))
        gate_rows.append(
            pd.DataFrame(
                {
                    "held_out_set": held_out,
                    "Age": test["Age"].to_numpy(),
                    "cluster": fold.clusters(test),
                    **{f"gate_{name}": values for name, values in gate_values.items()},
                }
            )
        )
        print(f"fold done: held-out set {held_out} (K={chosen_k[held_out]})", flush=True)

    pairs = [
        adjusted_rand_score(a, b)
        for i, a in enumerate(cluster_assignments)
        for b in cluster_assignments[i + 1 :]
    ]
    diagnostics = {
        "chosen_clusters_per_held_out_set": chosen_k,
        "chosen_gate_penalty_per_held_out_set": chosen_penalty,
        "cluster_stability_ari_mean": round(float(np.mean(pairs)), 4),
        "cluster_stability_ari_min": round(float(np.min(pairs)), 4),
    }
    return pd.DataFrame(predictions), pd.concat(gate_rows, ignore_index=True), diagnostics


def per_set_metrics(predictions: pd.DataFrame, y: pd.Series, groups: pd.Series) -> pd.DataFrame:
    y_cls = arithmetic_class(y)
    rows = []
    for name in predictions:
        for set_id in sorted(groups.unique()):
            mask = (groups == set_id).to_numpy()
            pred = predictions[name].to_numpy()[mask]
            rows.append(
                {
                    "model": name,
                    "held_out_set": int(set_id),
                    "n_test": int(mask.sum()),
                    "r2": r2_score(y[mask], pred),
                    "rmse": mean_squared_error(y[mask], pred) ** 0.5,
                    "balanced_accuracy_thresholded": balanced_accuracy_score(
                        y_cls[mask], arithmetic_class(pd.Series(pred))
                    ),
                }
            )
    return pd.DataFrame(rows)


def cluster_bootstrap(diff: np.ndarray, groups: np.ndarray, rng: np.random.Generator, n_boot: int) -> list[float]:
    """95% CI of mean paired loss difference, resampling sets then children within sets."""
    by_set = [diff[groups == s] for s in np.unique(groups)]
    means = []
    for _ in range(n_boot):
        sampled = [by_set[i] for i in rng.integers(0, len(by_set), len(by_set))]
        means.append(np.mean(np.concatenate([rng.choice(d, len(d)) for d in sampled])))
    return [round(float(q), 5) for q in np.percentile(means, [2.5, 97.5])]


def compare(
    predictions: pd.DataFrame, metrics: pd.DataFrame, y: pd.Series, groups: pd.Series, n_boot: int
) -> list[dict[str, object]]:
    rng = np.random.default_rng(SEED)
    r2 = metrics.pivot(index="held_out_set", columns="model", values="r2")
    comparisons = []
    for reference in ["cognition_only", "baseline_hybrid_stacking", "residual_constant_gate"]:
        for candidate in ["page", "gate_age_only", "gate_cluster_only", "residual_full"]:
            loss_reference = (y - predictions[reference]) ** 2
            loss_candidate = (y - predictions[candidate]) ** 2
            diff = (loss_reference - loss_candidate).to_numpy()
            delta_r2 = r2[candidate] - r2[reference]
            comparisons.append(
                {
                    "candidate": candidate,
                    "reference": reference,
                    "mean_delta_r2_over_sets": round(float(delta_r2.mean()), 4),
                    "sets_improved": int((delta_r2 > 0).sum()),
                    "wilcoxon_p_over_6_sets": round(float(wilcoxon(delta_r2).pvalue), 4),
                    "mean_mse_reduction": round(float(diff.mean()), 5),
                    "mse_reduction_ci95_cluster_bootstrap": cluster_bootstrap(diff, groups.to_numpy(), rng, n_boot),
                }
            )
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shuffle-target", action="store_true", help="leakage check: permute target within sets")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    df = pd.read_csv(DATA)
    y = df[TARGET].astype(float)
    groups = df[GROUP]
    output = OUTPUT
    if args.shuffle_target:
        rng = np.random.default_rng(SEED)
        y = y.groupby(groups).transform(lambda s: rng.permutation(s.to_numpy()))
        output = OUTPUT / "shuffled_target_check"
    output.mkdir(parents=True, exist_ok=True)

    predictions, gates, diagnostics = run_loso(df, y)
    metrics = per_set_metrics(predictions, y, groups)
    summary = (
        metrics.groupby("model")
        .agg(
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            r2_worst_set=("r2", "min"),
            rmse_mean=("rmse", "mean"),
            balanced_accuracy_mean=("balanced_accuracy_thresholded", "mean"),
        )
        .round(4)
        .sort_values("r2_mean", ascending=False)
    )
    gate_summary = gates.groupby("held_out_set")[[c for c in gates if c.startswith("gate_")]].mean().round(3)
    diagnostics["gate_page_vs_age_corr"] = round(float(gates["gate_page"].corr(gates["Age"])), 4)

    report = {
        "status": "exploratory pilot; design chosen after inspecting this dataset",
        "shuffled_target": args.shuffle_target,
        "summary": summary.reset_index().to_dict(orient="records"),
        "comparisons": compare(predictions, metrics, y, groups, args.bootstrap),
        "mean_gate_per_held_out_set": gate_summary.reset_index().to_dict(orient="records"),
        "diagnostics": diagnostics,
    }
    metrics.to_csv(output / "per_set_metrics.csv", index=False)
    gates.to_csv(output / "gates.csv", index=False)
    (output / "page_pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(summary.to_string())
    print(gate_summary.to_string())
    print(json.dumps({"comparisons": report["comparisons"], "diagnostics": diagnostics}, indent=2))


if __name__ == "__main__":
    main()
