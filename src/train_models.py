from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "participants.csv"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
SEED = 42

NUMERIC_FEATURES = [
    "Age",
    "TIV",
    "Zreading",
    "Zcomparison",
    "ZMatrix",
    "ZVocabulary",
    "GMV_left_AG",
    "GMV_left_hipp",
    "GMV_left_IFG",
    "GMV_left_IPS",
    "GMV_left_MTG",
    "GMV_right_hipp",
    "GMV_right_IPS",
]
CATEGORICAL_FEATURES = ["Sex", "ADHD"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "ZArithmetic"
GROUP = "Set"


def preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric, NUMERIC_FEATURES), ("categorical", categorical, CATEGORICAL_FEATURES)]
    )


def regression_models() -> dict[str, object]:
    def pipe(model: object) -> Pipeline:
        return Pipeline([("preprocess", preprocessor()), ("model", model)])

    ridge = pipe(Ridge(alpha=1.0))
    svr = pipe(SVR(C=3.0, epsilon=0.1, kernel="rbf"))
    forest = pipe(
        RandomForestRegressor(
            n_estimators=500,
            min_samples_leaf=4,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=-1,
        )
    )
    stacking = StackingRegressor(
        estimators=[("ridge", ridge), ("svr", svr), ("forest", forest)],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 13)),
        cv=5,
        n_jobs=-1,
    )
    return {"ridge": ridge, "svr": svr, "random_forest": forest, "hybrid_stacking": stacking}


def classification_models() -> dict[str, object]:
    def pipe(model: object) -> Pipeline:
        return Pipeline([("preprocess", preprocessor()), ("model", model)])

    logistic = pipe(
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000, random_state=SEED)
    )
    svm = pipe(SVC(C=3.0, kernel="rbf", class_weight="balanced", random_state=SEED))
    forest = pipe(
        RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        )
    )
    stacking = StackingClassifier(
        estimators=[("logistic", logistic), ("svm", svm), ("forest", forest)],
        final_estimator=LogisticRegression(class_weight="balanced", max_iter=4000),
        stack_method="auto",
        cv=5,
        n_jobs=-1,
    )
    return {"logistic": logistic, "svm": svm, "random_forest": forest, "hybrid_stacking": stacking}


def arithmetic_class(z: pd.Series) -> pd.Series:
    return pd.cut(
        z,
        bins=[-np.inf, -0.5, 0.5, np.inf],
        labels=["low", "typical", "high"],
        include_lowest=True,
    ).astype(str)


def evaluate_regression(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    cv = GroupKFold(n_splits=groups.nunique())
    for model_name, model in regression_models().items():
        for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), start=1):
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = model.predict(X.iloc[test_idx])
            rows.append(
                {
                    "model": model_name,
                    "fold": fold,
                    "held_out_set": int(groups.iloc[test_idx].iloc[0]),
                    "n_test": int(len(test_idx)),
                    "mae": mean_absolute_error(y.iloc[test_idx], pred),
                    "rmse": mean_squared_error(y.iloc[test_idx], pred) ** 0.5,
                    "r2": r2_score(y.iloc[test_idx], pred),
                }
            )
    return pd.DataFrame(rows)


def evaluate_classification(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    cv = GroupKFold(n_splits=groups.nunique())
    for model_name, model in classification_models().items():
        for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), start=1):
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = model.predict(X.iloc[test_idx])
            rows.append(
                {
                    "model": model_name,
                    "fold": fold,
                    "held_out_set": int(groups.iloc[test_idx].iloc[0]),
                    "n_test": int(len(test_idx)),
                    "balanced_accuracy": balanced_accuracy_score(y.iloc[test_idx], pred),
                    "macro_f1": f1_score(y.iloc[test_idx], pred, average="macro"),
                }
            )
    return pd.DataFrame(rows)


def summarize(metrics: pd.DataFrame, columns: list[str]) -> list[dict[str, object]]:
    summary = metrics.groupby("model")[columns].agg(["mean", "std"]).round(4)
    summary.columns = ["_".join(col) for col in summary.columns]
    return summary.reset_index().to_dict(orient="records")


def main() -> None:
    df = pd.read_csv(DATA)
    X = df[FEATURES].copy()
    y_reg = df[TARGET].astype(float)
    y_cls = arithmetic_class(y_reg)
    groups = df[GROUP]

    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    reg = evaluate_regression(X, y_reg, groups)
    cls = evaluate_classification(X, y_cls, groups)
    reg.to_csv(REPORTS / "regression_fold_metrics.csv", index=False)
    cls.to_csv(REPORTS / "classification_fold_metrics.csv", index=False)

    report = {
        "rows": int(len(df)),
        "features": FEATURES,
        "target": TARGET,
        "grouping": GROUP,
        "class_rule": {"low": "z < -0.5", "typical": "-0.5 <= z <= 0.5", "high": "z > 0.5"},
        "class_counts": {str(k): int(v) for k, v in y_cls.value_counts().items()},
        "regression": summarize(reg, ["mae", "rmse", "r2"]),
        "classification": summarize(cls, ["balanced_accuracy", "macro_f1"]),
    }
    (REPORTS / "model_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    final_regressor = regression_models()["hybrid_stacking"].fit(X, y_reg)
    final_classifier = classification_models()["hybrid_stacking"].fit(X, y_cls)
    joblib.dump(final_regressor, MODELS / "hybrid_regressor.joblib")
    joblib.dump(final_classifier, MODELS / "hybrid_classifier.joblib")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
