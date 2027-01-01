"""Model bundle:  (``pipeline.joblib`` + ``model_info.json``).

The bundle is self-describing: ``model_info.json`` embeds the feature contract, so a serving
container needs only scikit-learn, pandas and joblib (no MLflow, no access to this repo).
Load only bundles you trust: joblib files are pickles.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from .config import TrainConfig
from .contract import FeatureContract
from .evaluation import scalar_metrics
from .provenance import environment_info, git_info, sha256_file, utc_now_iso
from .training import CandidateResult, PreparedData

SCHEMA_VERSION = 1
PIPELINE_FILE = "pipeline.joblib"
INFO_FILE = "model_info.json"


class BundleError(RuntimeError):
    """The bundle is missing files, corrupted or inconsistent."""


@dataclass
class Bundle:
    pipeline: Any
    info: dict[str, Any]

    @property
    def contract(self) -> FeatureContract:
        return FeatureContract.from_dict(self.info["feature_contract"])

    @property
    def threshold(self) -> float:
        return float(self.info["threshold"])

    @property
    def model_version(self) -> str | None:
        return self.info.get("model_version")


def build_model_info(
    result: CandidateResult,
    prepared: PreparedData,
    config: TrainConfig,
    registry: dict[str, Any] | None = None,
    stub: bool = False,
    git: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble ``model_info.json``. ``registry`` = {version, run_id, model_uri, alias}."""
    registry = registry or {}
    split = prepared.split
    return {
        "schema_version": SCHEMA_VERSION,
        "registered_model_name": config.registered_model_name,
        "model_version": registry.get("version"),
        "run_id": registry.get("run_id"),
        "model_uri": registry.get("model_uri"),
        "alias": registry.get("alias"),
        "stub": stub,
        "model_name": result.name,
        "model_type": result.spec.type,
        "model_params": result.params,
        "feature_contract_version": prepared.contract.version,
        "feature_columns": prepared.contract.feature_columns,
        "positive_class": prepared.contract.positive_class,
        "threshold": config.threshold,
        "primary_metric": config.primary_metric,
        "validation_metrics": scalar_metrics(result.metrics),
        "data_sha256": prepared.data_sha256,
        "split": {
            "seed": split.seed,
            "fractions": split.fractions,
            "counts": split.counts(),
            "allocation_sha256": split.allocation_sha256,
        },
        "extras": dict(prepared.extras),
        "git": git if git is not None else git_info(config.root),
        "environment": environment_info(),
        "created_at_utc": utc_now_iso(),
        "feature_contract": prepared.contract.to_dict(),
    }


def save_bundle(pipeline: Any, info: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out / PIPELINE_FILE)
    info = {**info, "pipeline_sha256": sha256_file(out / PIPELINE_FILE)}
    (out / INFO_FILE).write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out


def environment_warnings(info: dict[str, Any]) -> list[str]:
    """Differences between the training environment and this process that can break loading."""
    now = environment_info()
    then = info.get("environment", {})
    out = []
    if then.get("python", "").split(".")[:2] != now["python"].split(".")[:2]:
        out.append(f"python {then.get('python')} (training) vs {now['python']} (now)")
    for pkg in ("scikit-learn", "pandas", "numpy"):
        before = then.get("packages", {}).get(pkg)
        if before and before != now["packages"][pkg]:
            out.append(f"{pkg} {before} (training) vs {now['packages'][pkg]} (now)")
    return out


def load_bundle(directory: str | Path, verify: bool = True) -> Bundle:
    """Load a trusted bundle without fitting anything; verifies the pipeline file hash."""
    d = Path(directory)
    for name in (PIPELINE_FILE, INFO_FILE):
        if not (d / name).exists():
            raise BundleError(f"bundle incomplete: {d / name} not found")
    try:
        info = json.loads((d / INFO_FILE).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BundleError(f"bundle incomplete: {d / INFO_FILE} is not valid JSON") from exc
    if info.get("schema_version") != SCHEMA_VERSION:
        raise BundleError(f"unsupported bundle schema_version {info.get('schema_version')}")
    if verify:
        actual = sha256_file(d / PIPELINE_FILE)
        if actual != info.get("pipeline_sha256"):
            raise BundleError(
                f"{PIPELINE_FILE} does not match the hash recorded in {INFO_FILE} "
                "(corrupted, replaced or wrong model_info)"
            )
    for message in environment_warnings(info):
        warnings.warn(f"bundle environment differs: {message}", stacklevel=2)
    return Bundle(pipeline=joblib.load(d / PIPELINE_FILE), info=info)
