"""A stub model bundle on synthetic data so B (tests/CI) and C (API) can start immediately.

It goes through exactly the same builders, contract and bundle format as the real model.
It is NOT a usable churn model: its metrics describe synthetic data only.
"""

from __future__ import annotations

from pathlib import Path

from .bundle import build_model_info, save_bundle
from .config import ModelSpec, TrainConfig
from .splitting import split_by_customer
from .synthetic import make_bank_customers
from .training import PreparedData, fit_candidate


def make_stub_bundle(
    config: TrainConfig, out_dir: str | Path, n: int = 1500, seed: int = 0
) -> Path:
    contract = config.load_contract()
    df = make_bank_customers(n, seed=seed)
    split = split_by_customer(df, contract, config.seed, config.fractions)
    prepared = PreparedData(
        contract=contract, split=split, data_sha256="synthetic-stub", source_name="synthetic"
    )
    spec = ModelSpec("stub_logistic_regression", "logistic_regression", {"max_iter": 500})
    result = fit_candidate(spec, prepared, config)
    registry = {"version": "stub", "run_id": None, "model_uri": None, "alias": None}
    info = build_model_info(result, prepared, config, registry=registry, stub=True)
    return save_bundle(result.pipeline, info, out_dir)
