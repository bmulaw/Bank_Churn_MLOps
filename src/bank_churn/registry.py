"""MLflow Model Registry: versions, aliases, fresh-process loading and bundle export.

Vocabulary (TP03): the *run ID* says which execution produced a result; the *logged-model URI*
says which model artifact to load; *registered name + version* is the managed model; an *alias*
(``candidate``, ``champion``) is a mutable pointer, not a copy and not a deployment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.artifacts
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .bundle import save_bundle
from .config import TrainConfig
from .evaluation import positive_scores
from .provenance import git_info, utc_now_iso
from .training import PreparedData, nan_to_none


class RegistryError(RuntimeError):
    """A registry lookup or consistency check failed."""


def version_of(model_version) -> str:
    """MLflow returns versions as int in some places and str in others: always use this."""
    return str(model_version.version)


def model_uri_for_alias(config: TrainConfig, alias: str) -> str:
    return f"models:/{config.registered_model_name}@{alias}"

def get_alias_version(config: TrainConfig, alias: str) -> ModelVersion | None:
    """The ModelVersion an alias points to, or ``None`` if the alias is not set."""
    try:
        return MlflowClient().get_model_version_by_alias(config.registered_model_name, alias)
    except MlflowException as exc:
        if exc.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise

def set_alias(config: TrainConfig, alias: str, version: str | int) -> None:
    client = MlflowClient()
    try:
        client.get_model_version(config.registered_model_name, str(version))
    except MlflowException as exc:
        raise RegistryError(
            f"{config.registered_model_name} has no version {version}"
        ) from exc
    client.set_registered_model_alias(config.registered_model_name, alias, str(version))


def register_and_alias(
    config: TrainConfig,
    model_uri: str,
    run_id: str,
    alias: str | None = None,
    tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Register a logged pipeline as the next numbered version and point ``alias`` at it.

    The returned version is whatever MLflow assigned: never assume it is 1.
    """
    alias = alias or config.candidate_alias
    name = config.registered_model_name
    mv = mlflow.register_model(model_uri, name, tags={"source_run_id": run_id, **(tags or {})})
    set_alias(config, alias, mv.version)
    return {
        "registered_model_name": name,
        "version": str(mv.version),
        "alias": alias,
        "run_id": run_id,
        "model_uri": model_uri,
    }


def resolve_current(config: TrainConfig) -> ModelVersion | None:
    """The model currently in force: ``champion`` if set, else ``candidate``, else ``None``."""
    return get_alias_version(config, config.champion_alias) or get_alias_version(
        config, config.candidate_alias
    )


def load_registered(config: TrainConfig, alias: str | None = None, version: str | None = None):
    """Load a registered pipeline (no fit, no training code) via alias or explicit version."""
    name = config.registered_model_name
    uri = (
        f"models:/{name}/{version}"
        if version is not None
        else model_uri_for_alias(config, alias or config.candidate_alias)
    )
    try:
        return mlflow.sklearn.load_model(uri)
    except MlflowException as exc:
        raise RegistryError(f"cannot load {uri}: {exc}") from exc


def export_bundle(config: TrainConfig, alias: str, out_dir: str | Path) -> Path:
    """Write the A -> C bundle (pipeline.joblib + model_info.json) for a registered alias."""
    mv = get_alias_version(config, alias)
    if mv is None:
        raise RegistryError(f"alias '{alias}' is not set on {config.registered_model_name}")
    run_id = mv.run_id or (mv.tags or {}).get("source_run_id")
    if not run_id:
        raise RegistryError(f"version {version_of(mv)} has no source run; cannot read provenance")
    info = mlflow.artifacts.load_dict(f"runs:/{run_id}/provenance.json")
    info.update(
        {
            "registered_model_name": config.registered_model_name,
            "model_version": version_of(mv),
            "run_id": run_id,
            "model_uri": f"models:/{config.registered_model_name}/{version_of(mv)}",
            "alias": alias,
            "stub": False,
        }
    )
    pipeline = load_registered(config, version=version_of(mv))
    return save_bundle(pipeline, info, out_dir)


# ------------------------------------------------------- registration record
def reference_records(prepared: PreparedData, pipeline, n: int = 5) -> list[dict[str, Any]]:
    """A few validation customers with the probabilities the training process produced."""
    frame = prepared.split.valid.head(n)
    X = prepared.contract.parse_features(frame)
    scores = positive_scores(pipeline, X, prepared.contract.positive_class)
    out = []
    for (_, row), cid, score in zip(X.iterrows(), frame[prepared.contract.id_column], scores,
                                    strict=True):
        record = {prepared.contract.id_column: int(cid), **row.to_dict()}
        record["expected_churn_probability"] = float(score)
        out.append(record)
    return nan_to_none(out)


def write_registration_record(
    path: str | Path,
    config: TrainConfig,
    registry: dict[str, Any],
    prepared: PreparedData,
    pipeline,
    model_name: str,
    primary_metric_value: float,
) -> Path:
    git = git_info(config.root)
    record = {
        **registry,
        "model_name": model_name,
        "primary_metric": config.primary_metric,
        "validation_primary_metric": primary_metric_value,
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "data_sha256": prepared.data_sha256,
        "allocation_sha256": prepared.split.allocation_sha256,
        "tracking_uri": config.tracking_uri,
        "created_at_utc": utc_now_iso(),
        "reference_records": reference_records(prepared, pipeline),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def verify_registered(
    config: TrainConfig, record_path: str | Path, alias: str | None = None, atol: float = 1e-6
) -> dict[str, Any]:
    """Fresh-process check: load by alias, never fit, compare with the recorded predictions."""
    record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    alias = alias or record.get("alias") or config.candidate_alias
    mv = get_alias_version(config, alias)
    if mv is None:
        raise RegistryError(f"alias '{alias}' is not set on {config.registered_model_name}")
    contract = config.load_contract()
    pipeline = load_registered(config, alias=alias)
    frame = pd.DataFrame(record["reference_records"])
    X = contract.parse_features(frame)
    scores = positive_scores(pipeline, X, contract.positive_class)
    expected = frame["expected_churn_probability"].to_numpy(dtype=float)
    max_diff = float(np.max(np.abs(scores - expected)))
    moved = version_of(mv) != str(record.get("version"))
    return {
        "ok": bool(max_diff <= atol),
        "max_abs_diff": max_diff,
        "tolerance": atol,
        "n_records": len(frame),
        "alias": alias,
        "loaded_version": version_of(mv),
        "recorded_version": str(record.get("version")),
        "alias_moved_since_registration": moved,
        "model_uri": model_uri_for_alias(config, alias),
    }
