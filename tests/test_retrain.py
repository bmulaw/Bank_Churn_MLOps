import contextlib
import json

import pandas as pd
import pytest
from helpers import make_test_config
from mlflow.exceptions import MlflowException

from bank_churn import registry, retrain, training
from bank_churn.config import ModelSpec
from bank_churn.contract import ContractError
from bank_churn.retrain import RetrainError
from bank_churn.synthetic import make_bank_customers
from bank_churn.tracking import MlflowObserver

NEW_ID_START = 50_000_000


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A project with v1 (HistGradientBoosting) registered as `candidate`."""
    cfg = make_test_config(tmp_path_factory.mktemp("retrain"))
    prepared = training.prepare_data(cfg)
    obs = MlflowObserver(cfg)
    spec = cfg.model("hist_gradient_boosting")
    with obs.candidate(spec):
        res = training.fit_candidate(spec, prepared, cfg)
        obs.record(res, prepared)
    rec = obs.records[spec.name]
    registry.register_and_alias(cfg, rec["model_uri"], rec["run_id"])
    return cfg, prepared


@pytest.fixture()
def cfg(world):
    cfg, _ = world
    registry.set_alias(cfg, cfg.candidate_alias, 1)
    with contextlib.suppress(MlflowException):
        registry.MlflowClient().delete_registered_model_alias(
            cfg.registered_model_name, cfg.champion_alias
        )
    return cfg


def new_batch(path, n=200, seed=77, older=True, start_id=NEW_ID_START):
    df = make_bank_customers(n, seed=seed, start_id=start_id)
    if older:
        df["age"] = (df["age"] + 12).clip(upper=92)
    df.to_csv(path, index=False)
    return df


def test_retrain_without_registered_model_explains_what_to_do(tmp_path):
    empty = make_test_config(tmp_path)
    with pytest.raises(RetrainError, match="train --track --register"):
        retrain.retrain(empty)


def test_retrain_registers_next_version_and_moves_only_candidate(cfg):
    report = retrain.retrain(cfg, reason="unit-test")
    version = report["candidate"]["version"]
    assert int(version) >= 2
    assert registry.version_of(registry.get_alias_version(cfg, "candidate")) == version
    assert registry.get_alias_version(cfg, "champion") is None  # never promotes
    assert report["reason"] == "unit-test" and report["current"]["version"] == "1"
    assert report["new_data"] == {"used": False}


def test_report_is_machine_readable_and_gate_ready(cfg):
    retrain.retrain(cfg)
    saved = json.loads((cfg.reports / "retrain_report.json").read_text())
    assert saved["candidate"]["run_id"] and saved["candidate"]["model_uri"]
    for side in ("current", "candidate"):
        assert {"average_precision", "precision", "recall", "f1"} <= set(saved[side]["metrics"])
    delta = (
        saved["candidate"]["metrics"]["average_precision"]
        - saved["current"]["metrics"]["average_precision"]
    )
    assert saved["primary_metric_delta"] == pytest.approx(delta)
    assert saved["candidate_beats_current_on_validation"] == (delta > 0)
    assert "never moves the champion" in saved["note_for_gate"]


def test_retrain_without_new_data_reproduces_current_model_scores(cfg):
    report = retrain.retrain(cfg)
    assert report["primary_metric_delta"] == pytest.approx(0.0, abs=1e-9)


def test_retrain_with_new_data_uses_it_and_scores_both_models_on_same_validation(cfg, tmp_path):
    new_batch(tmp_path / "new.csv")
    report = retrain.retrain(cfg, new_data_path=tmp_path / "new.csv", reason="drift:age")
    nd = report["new_data"]
    assert nd["used"] and nd["rows"] == 200
    assert nd["rows_to_train"] + nd["rows_to_valid"] == 200
    assert report["validation"]["n"] == 160 + nd["rows_to_valid"]
    import mlflow

    tags = mlflow.get_run(report["candidate"]["run_id"]).data.tags
    assert tags["retrain_reason"] == "drift:age" and tags["extra_new_data_sha256"] == nd["sha256"]
    assert tags["replaces_version"] == "1"


def test_current_is_the_champion_when_one_is_set(cfg, tmp_path):
    first = retrain.retrain(cfg)  # creates another version
    registry.set_alias(cfg, "champion", first["candidate"]["version"])
    second = retrain.retrain(cfg)
    assert second["current"]["version"] == first["candidate"]["version"]


@pytest.mark.parametrize("split_name", ["train", "valid", "test"])
def test_overlapping_customer_ids_are_rejected(cfg, tmp_path, world, split_name):
    _, prepared = world
    df = new_batch(tmp_path / "new.csv", n=60)  # fresh ids ...
    df.loc[0, "customer_id"] = int(prepared.split.frame(split_name).customer_id.iloc[0])  # ... +1
    df.to_csv(tmp_path / "new.csv", index=False)
    with pytest.raises(RetrainError, match=f"'{split_name}' split"):
        retrain.retrain(cfg, new_data_path=tmp_path / "new.csv")


def test_too_few_rows_missing_columns_and_bad_values_are_rejected(cfg, tmp_path):
    contract = cfg.load_contract()
    p = tmp_path / "n.csv"
    new_batch(p, n=5)
    with pytest.raises(RetrainError, match="at least"):
        retrain.load_new_data(p, contract)
    new_batch(p, n=60).drop(columns=["age"]).to_csv(p, index=False)
    with pytest.raises(ContractError, match="age"):
        retrain.load_new_data(p, contract)
    bad = make_bank_customers(60, seed=3, start_id=NEW_ID_START)
    bad.loc[0, "age"] = -1
    bad.to_csv(p, index=False)
    with pytest.raises(ContractError, match="below minimum"):
        retrain.load_new_data(p, contract)
    dup = make_bank_customers(60, seed=3, start_id=NEW_ID_START)
    dup.loc[1, "customer_id"] = dup.loc[0, "customer_id"]
    dup.to_csv(p, index=False)
    with pytest.raises(RetrainError, match="duplicate"):
        retrain.load_new_data(p, contract)
    with pytest.raises(FileNotFoundError):
        retrain.load_new_data(tmp_path / "ghost.csv", contract)


def test_augment_keeps_test_split_and_stays_disjoint(cfg, world, tmp_path):
    _, prepared = world
    df = new_batch(tmp_path / "new.csv", n=100)
    aug = retrain.augment(prepared, df, cfg, "sha")
    assert aug.split.test.equals(prepared.split.test)
    assert len(aug.split.train) + len(aug.split.valid) == 480 + 160 + 100
    assert aug.split.allocation_sha256 != prepared.split.allocation_sha256
    ids = [set(aug.split.frame(n).customer_id) for n in ("train", "valid", "test")]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert aug.extras["retrain"] is True
    with pytest.raises(training.ReservedSplitError):
        aug.xy("test")


def test_split_new_data_handles_single_class_batches(cfg):
    contract = cfg.load_contract()
    df = make_bank_customers(50, seed=1, start_id=NEW_ID_START)
    df["churn"] = 0
    a, b = retrain.split_new_data(df, contract, 0.3, seed=1)
    assert len(a) + len(b) == 50 and len(b) == 15


def test_pick_spec_priority(cfg):
    assert retrain.pick_spec(cfg, "random_forest", {}).name == "random_forest"
    assert retrain.pick_spec(cfg, None, {"model_name": "logistic_regression"}).name == (
        "logistic_regression"
    )
    assert retrain.pick_spec(cfg, None, {}).type == cfg.retrain_default_model_type
    assert retrain.pick_spec(cfg, "dummy_baseline", {}).type != "dummy"  # never the baseline
    assert isinstance(retrain.pick_spec(cfg, "hist_gradient_boosting", {}), ModelSpec)


def test_retrained_candidate_exports_a_valid_bundle(cfg, tmp_path):
    report = retrain.retrain(cfg)
    out = registry.export_bundle(cfg, "candidate", tmp_path / "b")
    info = json.loads((out / "model_info.json").read_text())
    assert info["model_version"] == report["candidate"]["version"]
    assert pd.notna(info["validation_metrics"]["average_precision"])
