from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "participants.csv"
REPORT = ROOT / "reports" / "data_audit.json"
EXPECTED_COLUMNS = {
    "Participant_ID",
    "Set",
    "Sex",
    "Age",
    "ZArithmetic",
    "TIV",
    "ADHD",
    "Scanning_site",
    "ArithTest",
}


def main() -> None:
    raw = DATA.read_bytes()
    df = pd.read_csv(DATA)
    missing_required = sorted(EXPECTED_COLUMNS.difference(df.columns))
    duplicate_ids = int(df["Participant_ID"].duplicated().sum())

    audit = {
        "file": str(DATA),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_required_columns": missing_required,
        "duplicate_participant_ids": duplicate_ids,
        "total_missing_cells": int(df.isna().sum().sum()),
        "age_min": float(df["Age"].min()),
        "age_max": float(df["Age"].max()),
        "sets": {str(k): int(v) for k, v in df["Set"].value_counts().sort_index().items()},
        "sex": {str(k): int(v) for k, v in df["Sex"].value_counts().items()},
        "adhd": {str(k): int(v) for k, v in df["ADHD"].value_counts().items()},
        "sites": {str(k): int(v) for k, v in df["Scanning_site"].value_counts().items()},
        "arithmetic_tests": {
            str(k): int(v) for k, v in df["ArithTest"].value_counts().items()
        },
        "target_summary": {
            key: float(value)
            for key, value in df["ZArithmetic"].describe().to_dict().items()
        },
    }

    if missing_required or duplicate_ids or len(df) != 536:
        raise ValueError(f"Dataset integrity check failed: {audit}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
