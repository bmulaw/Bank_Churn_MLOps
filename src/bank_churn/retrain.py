"""Retrain command: the "drift trigger" handoff (B -> A) and its output for the gate (A -> B).

``retrain`` trains a *new candidate* on the original training split plus (optionally) a batch
of new labelled customers, evaluates both the candidate and the model currently in force on
the **same** validation customers, logs the run to MLflow, registers the next numbered version
and points the ``candidate`` alias at it. It does NOT promote: the promotion gate (Person B)
reads ``reports/retrain_report.json`` and decides; Person C deploys.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from . import registry
from .config import ModelSpec, TrainConfig
from .contract import FeatureContract
from .evaluation import evaluate
from .provenance import git_info, sha256_file, utc_now_iso
from .splitting import DataSplit, allocation_hash
from .tracking import MlflowObserver
from .training import PreparedData, fit_candidate, nan_to_none, prepare_data

MIN_NEW_ROWS = 20


class RetrainError(RuntimeError):
    """Retraining cannot proceed safely."""


def load_new_data(path: str | Path, contract: FeatureContract) -> pd.DataFrame:
    """Labelled customers observed after the original snapshot (same columns as the raw CSV)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"new data file not found: {path}")
    df = pd.read_csv(path)
    contract.check_columns(df, contract.training_columns, "new data")
    if df[contract.id_column].duplicated().any():
        raise RetrainError("new data contains duplicate customer ids")
    if len(df) < MIN_NEW_ROWS:
        raise RetrainError(f"new data has {len(df)} rows; at least {MIN_NEW_ROWS} are required")
    contract.parse_features(df)  # schema/type/bounds failures surface now, not mid-training
    contract.encode_target(df[contract.target_column])
    return df


def check_no_id_overlap(new_df: pd.DataFrame, prepared: PreparedData) -> None:
    """New customers must be new: overlapping IDs would leak validation/test into training."""
    ids = set(new_df[prepared.contract.id_column])
    for name in ("train", "valid", "test"):
        overlap = ids & set(prepared.split.frame(name)[prepared.contract.id_column])
        if overlap:
            raise RetrainError(
                f"{len(overlap)} new customer id(s) already belong to the '{name}' split. "
                "Replayed rows must get fresh customer ids (e.g. original id + 10_000_000 * week) "
                "so reserved customers never enter training."
            )


def split_new_data(
    new_df: pd.DataFrame, contract: FeatureContract, valid_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the new batch into a training part and a validation part (by customer)."""
    y = contract.encode_target(new_df[contract.target_column])
    stratify = y if y.value_counts().min() >= 2 else None
    train_idx, valid_idx = train_test_split(
        new_df.index, test_size=valid_fraction, stratify=stratify, random_state=seed
    )
    return new_df.loc[train_idx].sort_index(), new_df.loc[valid_idx].sort_index()


def augment(
    prepared: PreparedData, new_df: pd.DataFrame, config: TrainConfig, new_data_sha256: str
) -> PreparedData:
    """Original train/valid/test plus the new batch spread over train and valid; test untouched."""
    check_no_id_overlap(new_df, prepared)
    contract = prepared.contract
    new_train, new_valid = split_new_data(
        new_df, contract, config.new_data_valid_fraction, config.seed
    )
    id_col = contract.id_column
    extra_alloc = pd.concat(
        [
            pd.DataFrame({id_col: new_train[id_col].to_numpy(), "split": "train"}),
            pd.DataFrame({id_col: new_valid[id_col].to_numpy(), "split": "valid"}),
        ]
    )
    allocation = pd.concat([prepared.split.allocation, extra_alloc], ignore_index=True)
    split: DataSplit = dataclasses.replace(
        prepared.split,
        train=pd.concat([prepared.split.train, new_train], ignore_index=True),
        valid=pd.concat([prepared.split.valid, new_valid], ignore_index=True),
        allocation=allocation.sort_values(id_col, ignore_index=True),
    )
    extras = {
        **prepared.extras,
        "retrain": True,
        "new_data_sha256": new_data_sha256,
        "new_rows_train": len(new_train),
        "new_rows_valid": len(new_valid),
        "combined_allocation_sha256": allocation_hash(split.allocation),
    }
    return PreparedData(
        contract=contract,
        split=split,
        data_sha256=prepared.data_sha256,
        source_name=prepared.source_name,
        extras=extras,
    )


def pick_spec(config: TrainConfig, requested: str | None, current_run_params: dict) -> ModelSpec:
    """Model to retrain: explicit request > the model behind the curr version > config default."""
    candidates = [
        requested,
        current_run_params.get("model_name"),
        config.retrain_default_model_type,
    ]
    for key in candidates:
        if not key:
            continue
        for spec in config.models:
            if key in (spec.name, spec.type) and spec.type != "dummy":
                return spec
    raise RetrainError(f"no learned model in the config matches {candidates}")


def _run_params(run_id: str | None) -> dict:
    if not run_id:
        return {}
    import mlflow

    return dict(mlflow.get_run(run_id).data.params)


def retrain(
    config: TrainConfig,
    new_data_path: str | Path | None = None,
    model: str | None = None,
    reason: str = "manual",
    tracking_uri: str | None = None,
    skip_hash_check: bool = False,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train, log and register the next candidate version; return (and save) the report."""
    from .tracking import configure_tracking

    configure_tracking(config, tracking_uri)
    current = registry.resolve_current(config)
    if current is None:
        raise RetrainError(
            "no registered model to replace: run `bank-churn train --track --register` first"
        )
    current_version = registry.version_of(current)
    current_run_id = current.run_id or (current.tags or {}).get("source_run_id")

    prepared = prepare_data(config, verify_hash=not skip_hash_check)
    new_info: dict[str, Any] = {"used": False}
    if new_data_path is not None:
        new_df = load_new_data(new_data_path, prepared.contract)
        new_sha = sha256_file(new_data_path)
        prepared = augment(prepared, new_df, config, new_sha)
        new_info = {
            "used": True,
            "path": str(new_data_path),
            "sha256": new_sha,
            "rows": len(new_df),
            "rows_to_train": prepared.extras["new_rows_train"],
            "rows_to_valid": prepared.extras["new_rows_valid"],
        }

    spec = pick_spec(config, model, _run_params(current_run_id))
    observer = MlflowObserver(
        config,
        tracking_uri,
        run_name_prefix="retrain-",
        extra_tags={"retrain_reason": reason, "replaces_version": current_version},
    )
    with observer.candidate(spec):
        result = fit_candidate(spec, prepared, config)
        observer.record(result, prepared)
    rec = observer.records[spec.name]
    registered = registry.register_and_alias(
        config,
        rec["model_uri"],
        rec["run_id"],
        alias=config.candidate_alias,
        tags={"retrain_reason": reason, "replaces_version": current_version},
    )

    X_valid, y_valid = prepared.xy("valid")
    current_pipeline = registry.load_registered(config, version=current_version)
    current_metrics = evaluate(
        current_pipeline, X_valid, y_valid, config.threshold, prepared.contract.positive_class
    )
    metric = config.primary_metric
    delta = result.metrics[metric] - current_metrics[metric]
    metrics_supplied = ("average_precision", "precision", "recall", "f1")
    report = {
        "triggered_at_utc": utc_now_iso(),
        "reason": reason,
        "primary_metric": metric,
        "validation": {
            "n": len(y_valid),
            "note": "current and candidate are scored on the SAME validation customers",
        },
        "current": {
            "version": current_version,
            "run_id": current_run_id,
            "metrics": {k: current_metrics[k] for k in metrics_supplied},
        },
        "candidate": {
            "version": registered["version"],
            "run_id": registered["run_id"],
            "model_uri": registered["model_uri"],
            "alias": registered["alias"],
            "model_name": spec.name,
            "metrics": {k: result.metrics[k] for k in metrics_supplied},
        },
        "primary_metric_delta": delta,
        "candidate_beats_current_on_validation": bool(delta > 0),
        "note_for_gate": (
            "Informational only. The promotion decision (validation AP, tests, API-vs-direct "
            "check) belongs to the promotion gate; this command never moves the champion alias."
        ),
        "new_data": new_info,
        "data_sha256": prepared.data_sha256,
        "git": git_info(config.root),
    }
    out = Path(report_path) if report_path else config.reports / "retrain_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nan_to_none(report), indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(out)
    return report
