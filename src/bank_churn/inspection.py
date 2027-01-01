"""TP01: a read-only inspection of the raw data that saves a machine-readable report.

Inspection never cleans, imputes, splits or trains.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .contract import FeatureContract
from .provenance import environment_info, sha256_file, utc_now_iso


def _blank_count(col: pd.Series) -> int:
    """Whitespace-only / empty strings. Differs from isna(): they are not null to pandas."""
    if pd.api.types.is_numeric_dtype(col):
        return 0
    return int(col.astype("string").str.strip().eq("").fillna(False).sum())


def build_report(
    df: pd.DataFrame,
    source_path: str | Path,
    contract: FeatureContract,
    source_sha256: str | None = None,
) -> dict[str, Any]:
    source_path = Path(source_path)
    target = contract.target_column
    counts = df[target].value_counts(dropna=False)
    total = len(df)

    missing = {
        c: {"null": int(df[c].isna().sum()), "blank_or_whitespace": _blank_count(df[c])}
        for c in df.columns
    }
    numeric_summary = {
        c: {
            "min": float(df[c].min()),
            "max": float(df[c].max()),
            "mean": round(float(df[c].mean()), 6),
            "std": round(float(df[c].std()), 6),
        }
        for c in contract.numeric_features + contract.binary_features
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    }
    categorical_levels: dict[str, Any] = {}
    for spec in contract.features:
        if spec.kind != "categorical":
            continue
        levels = df[spec.name].value_counts(dropna=False).to_dict()
        categorical_levels[spec.name] = {
            "counts": {str(k): int(v) for k, v in levels.items()},
            "levels_not_in_contract": sorted(
                str(k) for k in levels if str(k) not in spec.known_values
            ),
        }

    out_of_bounds: dict[str, int] = {}
    for spec in contract.features:
        if spec.kind == "numeric" and spec.name in df.columns:
            col = pd.to_numeric(df[spec.name], errors="coerce")
            n_bad = 0
            if spec.min is not None:
                n_bad += int((col < spec.min).sum())
            if spec.max is not None:
                n_bad += int((col > spec.max).sum())
            out_of_bounds[spec.name] = n_bad

    data = {
        "dimensions": {"rows": int(total), "columns": int(df.shape[1])},
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "roles": {
            "id": contract.id_column,
            "target": target,
            "numeric": contract.numeric_features,
            "categorical": contract.categorical_features,
            "binary": contract.binary_features,
            "columns_not_used": [c for c in df.columns if c not in contract.training_columns],
        },
        "target": {
            "column": target,
            "positive_class": contract.positive_class,
            "counts": {str(k): int(v) for k, v in counts.items()},
            "proportions": {str(k): round(float(v) / total, 6) for k, v in counts.items()},
        },
        "duplicate_customer_ids": int(df[contract.id_column].duplicated().sum()),
        "missing_values": missing,
        "numeric_summary": numeric_summary,
        "categorical_levels": categorical_levels,
        "values_outside_contract_bounds": out_of_bounds,
    }
    return {
        "report_version": 1,
        "source": {
            "file_name": source_path.name,
            "size_bytes": source_path.stat().st_size if source_path.exists() else None,
            "sha256": source_sha256 or (sha256_file(source_path) if source_path.exists() else None),
        },
        "contract_version": contract.version,
        "data": data,
        "environment": environment_info(),
        "generated_at_utc": utc_now_iso(),
    }


def save_report(report: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def compare_reports(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compare two inspection reports (TP01 section 4: environment recreation evidence).

    Timestamps and machine details are expected to differ and are ignored.
    """
    pkg_b = before["environment"]["packages"]
    pkg_a = after["environment"]["packages"]
    pkg_diff = {
        k: {"before": pkg_b.get(k), "after": pkg_a.get(k)}
        for k in sorted(set(pkg_b) | set(pkg_a))
        if pkg_b.get(k) != pkg_a.get(k)
    }
    before_sha256, after_sha256 = before["source"]["sha256"], after["source"]["sha256"]
    before_data, after_data = before["data"], after["data"]
    before_pyevn, after_pyenv = before["environment"]["python"], after["environment"]["python"]
    return {
        "source_hash_equal": before_sha256 == after_sha256,
        "data_statistics_equal": before_data == after_data,
        "python_equal": before_pyevn == after_pyenv,
        "package_differences": pkg_diff,
        "identical_environment": not pkg_diff and before_pyevn == after_pyenv,
    }
