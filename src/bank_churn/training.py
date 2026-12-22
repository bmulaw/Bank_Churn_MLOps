"""Training and fair comparison of candidates (TP02).

Same split, same ten features, same metric definitions for every candidate.
The test split is *reserved*: ``PreparedData.xy('test')`` refuses unless explicitly allowed.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
from sklearn.pipeline import Pipeline

from .config import ModelSpec, TrainConfig
from .contract import FeatureContract
from .dataset import load_raw, verify_sha256
from .evaluation import evaluate
from .pipeline import build_candidate
from .provenance import git_info, sha256_file, utc_now_iso
from .splitting import DataSplit, split_by_customer


class ReservedSplitError(RuntimeError):
    """Tried to read the reserved test split during model selection."""


class SelectionError(RuntimeError):
    """No valid candidate could be selected."""


@dataclass
class PreparedData:
    contract: FeatureContract
    split: DataSplit
    data_sha256: str
    source_name: str
    extras: dict[str, Any] = field(default_factory=dict)  # e.g. retrain provenance
    _xy: dict[str, tuple[pd.DataFrame, pd.Series]] = field(repr=False, default_factory=dict)

    def xy(self, name: str, allow_test: bool = False) -> tuple[pd.DataFrame, pd.Series]:
        if name == "test" and not allow_test:
            raise ReservedSplitError(
                "the test split is reserved: do not use it for candidate selection"
            )
        if name not in self._xy:
            frame = self.split.frame(name)
            self._xy[name] = (
                self.contract.parse_features(frame),
                self.contract.encode_target(frame[self.contract.target_column]),
            )
        return self._xy[name]


@dataclass
class CandidateResult:
    spec: ModelSpec
    pipeline: Pipeline
    params: dict[str, Any]
    fit_seconds: float
    metrics: dict[str, Any]

    @property
    def name(self) -> str:
        return self.spec.name


class Observer(Protocol):
    """Hook so tracking (MLflow) can wrap each candidate without duplicating the workflow."""

    def candidate(self, spec: ModelSpec) -> AbstractContextManager: ...

    def record(self, result: CandidateResult, prepared: PreparedData) -> None: ...


# --------------------------------------------------------------------- data
def prepare_data(
    config: TrainConfig,
    contract: FeatureContract | None = None,
    df: pd.DataFrame | None = None,
    verify_hash: bool = True,
) -> PreparedData:
    contract = contract or config.load_contract()
    if df is None:
        path = config.data_file
        sha = (
            verify_sha256(path, config.expected_sha256) if verify_hash else sha256_file(path)
        )
        df = load_raw(path, contract)
        source_name = path.name
    else:
        sha, source_name = "in-memory", "in-memory"
    split = split_by_customer(df, contract, config.seed, config.fractions)
    return PreparedData(contract=contract, split=split, data_sha256=sha, source_name=source_name)


def save_allocation(split: DataSplit, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    split.allocation.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------- candidates
def jsonable_params(estimator) -> dict[str, Any]:
    """Actual constructor settings of the estimator, restricted to JSON-friendly values."""
    out: dict[str, Any] = {}
    for key, value in estimator.get_params(deep=False).items():
        if value is None or isinstance(value, bool | int | float | str):
            out[key] = value
        else:
            out[key] = str(value)
    return out


def fit_candidate(spec: ModelSpec, prepared: PreparedData, config: TrainConfig) -> CandidateResult:
    pipeline = build_candidate(spec, prepared.contract, config.seed)  # fresh preprocessing
    X_train, y_train = prepared.xy("train")
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    X_valid, y_valid = prepared.xy("valid")
    metrics = evaluate(
        pipeline, X_valid, y_valid, config.threshold, prepared.contract.positive_class
    )
    return CandidateResult(
        spec=spec,
        pipeline=pipeline,
        params=jsonable_params(pipeline.named_steps["classifier"]),
        fit_seconds=round(fit_seconds, 4),
        metrics=metrics,
    )


def run_comparison(
    config: TrainConfig,
    prepared: PreparedData,
    specs: list[ModelSpec] | None = None,
    observer: Observer | None = None,
) -> list[CandidateResult]:
    results = []
    for spec in specs if specs is not None else list(config.models):
        ctx = observer.candidate(spec) if observer else nullcontext()
        with ctx:
            result = fit_candidate(spec, prepared, config)
            if observer:
                observer.record(result, prepared)
        results.append(result)
    return results


# ---------------------------------------------------------------- selection
def select_best(results: list[CandidateResult], config: TrainConfig) -> dict[str, Any]:
    """Apply the selection rule fixed in the config *before* training.

    Highest validation primary metric among learned models; anything within
    ``tie_tolerance`` of the best is a tie, broken by ``simplicity_order``.
    The baseline is reported but never selected.
    """
    metric = config.primary_metric
    learned = [r for r in results if r.spec.type != "dummy"]
    valid = [r for r in learned if not math.isnan(r.metrics[metric])]
    if not valid:
        raise SelectionError("no learned candidate produced a valid primary metric")
    best = max(valid, key=lambda r: r.metrics[metric])
    tied = [
        r for r in valid if best.metrics[metric] - r.metrics[metric] <= config.tie_tolerance + 1e-12
    ]
    rank = {name: i for i, name in enumerate(config.simplicity_order)}
    chosen = min(tied, key=lambda r: (rank.get(r.name, len(rank)), -r.metrics[metric]))
    if chosen.name == best.name:
        reason = f"'{chosen.name}' has the highest validation {metric} ({best.metrics[metric]:.4f})."
    else:
        reason = (
            f"'{best.name}' has the highest validation {metric} ({best.metrics[metric]:.4f}) but "
            f"'{chosen.name}' ({chosen.metrics[metric]:.4f}) is within the tie tolerance "
            f"{config.tie_tolerance} and is simpler, so the simpler model is selected."
        )
    return {
        "selected": chosen.name,
        "best_by_metric": best.name,
        "tie_group": sorted(r.name for r in tied),
        "primary_metric": metric,
        "tie_tolerance": config.tie_tolerance,
        "reason": reason,
    }


# ------------------------------------------------------------------ reports
def nan_to_none(obj: Any) -> Any:
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [nan_to_none(v) for v in obj]
    return obj


def comparison_rows(
    results: list[CandidateResult], decision: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for r in results:
        m = r.metrics
        rows.append(
            {
                "model": r.name,
                "type": r.spec.type,
                "val_average_precision": m["average_precision"],
                "val_precision": m["precision"],
                "val_recall": m["recall"],
                "val_f1": m["f1"],
                "val_accuracy": m["accuracy"],
                "val_roc_auc": m["roc_auc"],
                "fit_seconds": r.fit_seconds,
                "params": r.params,
                "confusion_matrix": m["confusion_matrix"],
                "selected": r.name == decision["selected"],
            }
        )
    return rows


def render_selection_note(
    rows: list[dict[str, Any]], decision: dict[str, Any], config: TrainConfig, meta: dict[str, Any]
) -> str:
    raw_eval = config.raw.get("evaluation", {})
    lines = [
        "# Model selection note",
        "",
        (
            f"*Generated {meta['generated_at_utc']} from commit `{meta['git']['commit'][:10]}`"
            f"{' (uncommitted changes present)' if meta['git']['dirty'] else ''}.*"
        ),
        "",
        "## Criterion chosen in advance",
        "",
        f"- Primary metric: **validation {config.primary_metric}** (from positive-class scores).",
        (
            "- Rationale (written in `configs/train.json` before training): "
            f"{raw_eval.get('primary_metric_rationale', 'n/a')}"
        ),
        f"- Supporting metrics at threshold {config.threshold}: precision, recall, F1, accuracy.",
        f"- Rule: {config.raw.get('selection', {}).get('rule', 'n/a')}",
        "- The test split was **not** used. Selection is based on validation only.",
        "",
        "## Candidates (same split, same features, same metric definitions)",
        "",
        "| Model | AP | Precision | Recall | F1 | Accuracy | Fit s | Selected |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['val_average_precision']:.4f} | {r['val_precision']:.4f} | "
            f"{r['val_recall']:.4f} | {r['val_f1']:.4f} | {r['val_accuracy']:.4f} | "
            f"{r['fit_seconds']:.2f} | {'yes' if r['selected'] else ''} |"
        )
    lines += [
        "",
        "## Decision",
        "",
        decision["reason"],
        "",
        f"Models inside the tie tolerance: {', '.join(decision['tie_group'])}.",
        "",
        "## Caveats",
        "",
        (
            "- One split, one seed: differences smaller than split-to-split noise are not "
            "evidence of a better algorithm."
        ),
        (
            "- Threshold 0.5 on uncalibrated probabilities; recall at 0.5 depends on the class "
            "imbalance and is not a business-optimised operating point."
        ),
        "- Fit durations are descriptive on this machine, not a deployment benchmark.",
        "",
        "## Provenance",
        "",
        f"- Raw data SHA-256: `{meta['data_sha256']}`",
        (
            f"- Split seed {meta['split']['seed']}, counts {meta['split']['counts']}, "
            f"allocation SHA-256 `{meta['split']['allocation_sha256']}`"
        ),
        f"- Feature contract version {meta['contract_version']}",
        "",
    ]
    return "\n".join(lines)


def write_comparison(
    results: list[CandidateResult],
    decision: dict[str, Any],
    prepared: PreparedData,
    config: TrainConfig,
    out_dir: str | Path | None = None,
) -> dict[str, Path]:
    out = Path(out_dir) if out_dir else config.reports
    out.mkdir(parents=True, exist_ok=True)
    rows = comparison_rows(results, decision)
    meta = {
        "generated_at_utc": utc_now_iso(),
        "git": git_info(config.root),
        "data_sha256": prepared.data_sha256,
        "contract_version": prepared.contract.version,
        "primary_metric": config.primary_metric,
        "threshold": config.threshold,
        "split": {
            "seed": prepared.split.seed,
            "fractions": prepared.split.fractions,
            "counts": prepared.split.counts(),
            "allocation_sha256": prepared.split.allocation_sha256,
        },
    }
    payload = {"meta": meta, "decision": decision, "candidates": rows}
    json_path = out / "model_comparison.json"
    json_path.write_text(json.dumps(nan_to_none(payload), indent=2) + "\n", encoding="utf-8")
    flat = [{k: v for k, v in r.items() if k not in ("params", "confusion_matrix")} for r in rows]
    csv_path = out / "model_comparison.csv"
    pd.DataFrame(flat).to_csv(csv_path, index=False)
    note_path = out / "selection_note.md"
    note_path.write_text(render_selection_note(rows, decision, config, meta), encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "note": note_path}
