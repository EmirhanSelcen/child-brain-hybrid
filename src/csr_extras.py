"""Supplementary analyses for the CSR-Fusion paper.

- Descriptive statistics of all predictors per cohort.
- Coefficients of the second-stage MRI model (standardized, residualized ROI volumes) in each
  outer leave-one-cohort-out fold, as an interpretability check.

Writes reports/csr_fusion/descriptives.csv and reports/csr_fusion/roi_coefficients.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from csr_fusion import GMV, OUTPUT, PRIMARY, CognitionCache, MriCorrection, load_data, mri_matrices
from train_models import GROUP, TARGET


def descriptives(df: pd.DataFrame) -> pd.DataFrame:
    def mean_sd(s: pd.Series) -> str:
        return f"{s.mean():.2f} ({s.std():.2f})"

    columns = {"Age (y)": "Age", "Reading (z)": "Zreading", "Number comparison (z)": "Zcomparison",
               "Matrices (z)": "ZMatrix", "Vocabulary (z)": "ZVocabulary", "TIV (cm³)": "TIV",
               "Left IFG GMV": "GMV_left_IFG", "Left MTG GMV": "GMV_left_MTG", "Left IPS GMV": "GMV_left_IPS"}
    rows = {}
    for cohort, part in [*df.groupby(GROUP), ("All", df)]:
        row = {label: mean_sd(part[col]) for label, col in columns.items()}
        row["Male (%)"] = f"{100 * (part['Sex'] == 'male').mean():.0f}"
        row["Arithmetic–IFG r"] = f"{part['GMV_left_IFG'].corr(part[TARGET]):.2f}"
        row["Arithmetic–Matrices r"] = f"{part['ZMatrix'].corr(part[TARGET]):.2f}"
        rows[str(cohort)] = row
    return pd.DataFrame(rows).T


def roi_coefficients(df: pd.DataFrame) -> pd.DataFrame:
    y = df[TARGET].to_numpy(float)
    groups = df[GROUP].to_numpy()
    cache = CognitionCache(df, y, groups, PRIMARY)
    M, C = mri_matrices(df, PRIMARY)
    sets = frozenset(np.unique(groups).tolist())
    rows = []
    for outer in sorted(sets):
        train_sets = sets - {outer}
        rows_train = np.isin(groups, list(train_sets))
        residual = y - cache.oof(train_sets)
        model = MriCorrection(PRIMARY.stage2).fit(M[rows_train], C[rows_train], residual[rows_train])
        rows.append(pd.Series(model.model.coef_, index=[g.replace("GMV_", "") for g in GMV], name=int(outer)))
    return pd.DataFrame(rows)


def main() -> None:
    df, _ = load_data()
    table = descriptives(df)
    table.to_csv(OUTPUT / "descriptives.csv")
    print(table.to_string())

    coefficients = roi_coefficients(df)
    summary = pd.DataFrame(
        {
            "mean": coefficients.mean(),
            "sd": coefficients.std(),
            "min": coefficients.min(),
            "max": coefficients.max(),
            "folds_positive": (coefficients > 0).sum(),
        }
    ).round(4)
    coefficients.to_csv(OUTPUT / "roi_coefficients.csv")
    print(coefficients.round(4).to_string())
    print(summary.to_string())


if __name__ == "__main__":
    main()
