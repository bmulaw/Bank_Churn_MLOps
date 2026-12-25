"""MLflow experiment tracking (TP03): one run per candidate, explicit logging.

Logged per run: params, ``val_*`` metrics, tags (git commit, data SHA-256), the validation
confusion matrix, a provenance JSON, train/validation dataset inputs and the complete fitted
pipeline (preprocessing + classifier) with a signature inferred from an input example.
"""

from __future__ import annotations

import math
import urllib.error
import urllib.request
import warnings
from contextlib import contextmanager
from typing import Any

import mlflow
import mlflow.data
import mlflow.sklearn
from mlflow.entities import Run

from .bundle import build_model_info
from .config import ModelSpec, TrainConfig
from .evaluation import scalar_metrics
from .provenance import git_info
from .training import CandidateResult, PreparedData


class TrackingUnavailableError(RuntimeError):
    """The MLflow tracking server cannot be reached."""


def ensure_server_reachable(uri: str, timeout: float = 3.0) -> None:
    """Fail fast (instead of minutes of client retries) when an HTTP server is not running."""
    if not uri.startswith(("http://", "https://")):
        return
    try:
        with urllib.request.urlopen(f"{uri.rstrip('/')}/health", timeout=timeout):
            return
    except (urllib.error.URLError, OSError) as exc:
        raise TrackingUnavailableError(
            f"MLflow server not reachable at {uri} ({exc}). Start it from the project root:\n"
            "  uv run mlflow server --host 127.0.0.1 --port 5000 "
            "--backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts"
        ) from exc


def configure_tracking(config: TrainConfig, tracking_uri: str | None = None) -> str:
    """Point MLflow at the server/DB and select (creating if needed) the experiment.

    With an HTTP tracking server the server decides where artifacts go. With a local database
    URI (sqlite:///...), artifacts are kept under ``<root>/mlartifacts`` so the layout matches
    the course's server command.
    """
    uri = tracking_uri or config.tracking_uri
    ensure_server_reachable(uri)
    mlflow.set_tracking_uri(uri)
    is_server = uri.startswith(("http://", "https://"))
    if not is_server and mlflow.get_experiment_by_name(config.experiment) is None:
        artifact_dir = config.root / "mlartifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(config.experiment, artifact_location=artifact_dir.as_uri())
    return mlflow.set_experiment(config.experiment).experiment_id


def candidate_params(result: CandidateResult, prepared: PreparedData, config: TrainConfig) -> dict:
    """Actual settings used: estimator type, every hyperparameter, split seed, threshold."""
    params: dict[str, Any] = {
        "model_name": result.name,
        "model_type": result.spec.type,
        "split_seed": prepared.split.seed,
        "threshold": config.threshold,
        "primary_metric": config.primary_metric,
        "feature_contract_version": prepared.contract.version,
    }
    params.update({f"clf_{k}": v for k, v in result.params.items()})
    return params


def candidate_tags(prepared: PreparedData, config: TrainConfig) -> dict[str, str]:
    git = git_info(config.root)
    extras = {f"extra_{k}": str(v) for k, v in prepared.extras.items()}
    return {
        **extras,
        "git_commit": str(git["commit"]),
        "git_dirty": str(git["dirty"]),
        "data_sha256": prepared.data_sha256,
        "allocation_sha256": prepared.split.allocation_sha256,
        "positive_class": str(prepared.contract.positive_class),
    }


class MlflowObserver:
    """Training observer: wraps every candidate in a run and records what produced it."""

    def __init__(
        self,
        config: TrainConfig,
        tracking_uri: str | None = None,
        run_name_prefix: str = "",
        extra_tags: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self.run_name_prefix = run_name_prefix
        self.extra_tags = dict(extra_tags or {})
        self.experiment_id = configure_tracking(config, tracking_uri)
        self.records: dict[str, dict[str, Any]] = {}

    @contextmanager
    def candidate(self, spec: ModelSpec):
        with mlflow.start_run(run_name=f"{self.run_name_prefix}{spec.name}") as run:
            self._run: Run = run
            yield run

    def record(self, result: CandidateResult, prepared: PreparedData) -> None:
        cfg = self.config
        run_id = self._run.info.run_id
        mlflow.log_params(candidate_params(result, prepared, cfg))
        mlflow.set_tags({**candidate_tags(prepared, cfg), **self.extra_tags})
        metrics = scalar_metrics(result.metrics, prefix="val_")
        metrics["fit_seconds"] = float(result.fit_seconds)
        mlflow.log_metrics({k: v for k, v in metrics.items() if not math.isnan(v)})
        confusion = result.metrics["confusion_matrix"]
        mlflow.log_dict(confusion, "validation_confusion_matrix.json")
        mlflow.log_dict(
            build_model_info(result, prepared, cfg, registry={"run_id": run_id}),
            "provenance.json",
        )
        target = prepared.contract.target_column
        mlflow.log_input(
            mlflow.data.from_pandas(prepared.split.train, name="bank_train", targets=target),
            context="training",
        )
        mlflow.log_input(
            mlflow.data.from_pandas(prepared.split.valid, name="bank_valid", targets=target),
            context="validation",
        )
        X_train, _ = prepared.xy("train")
        with warnings.catch_warnings():
            # Harmless hint about the integer *output* (class labels) in the inferred signature.
            warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")
            info = mlflow.sklearn.log_model(
                sk_model=result.pipeline,
                name=cfg.model_artifact_name,
                input_example=X_train.head(3),
                serialization_format="cloudpickle",
            )
        self.records[result.name] = {
            "run_id": run_id,
            "model_uri": info.model_uri,
            "model_id": getattr(info, "model_id", None),
        }
