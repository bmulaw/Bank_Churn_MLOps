import contextlib
import json

import numpy as np
import pytest
from helpers import make_test_config
from mlflow.exceptions import MlflowException

from bank_churn import prediction, registry, training
from bank_churn.bundle import load_bundle
from bank_churn.registry import RegistryError
from bank_churn.tracking import MlflowObserver


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Four tracked runs; HGB registered as v1 and logistic regression as v2."""
    cfg = make_test_config(tmp_path_factory.mktemp("registry"))
    prepared = training.prepare_data(cfg)
    observer = MlflowObserver(cfg)
    results = {r.name: r for r in training.run_comparison(cfg, prepared, observer=observer)}
    rec = observer.records
    v1 = registry.register_and_alias(
        cfg, rec["hist_gradient_boosting"]["model_uri"], rec["hist_gradient_boosting"]["run_id"]
    )
    v2 = registry.register_and_alias(
        cfg,
        rec["logistic_regression"]["model_uri"],
        rec["logistic_regression"]["run_id"],
        alias="challenger",
    )
    return cfg, prepared, results, v1, v2


def reset_aliases(cfg):
    registry.set_alias(cfg, cfg.candidate_alias, 1)
    client = registry.MlflowClient()
    with contextlib.suppress(MlflowException):  # champion alias may not be set
        client.delete_registered_model_alias(cfg.registered_model_name, cfg.champion_alias)


def test_versions_are_numbered_and_alias_points_at_the_registered_version(world):
    cfg, _, _, v1, v2 = world
    assert (v1["version"], v2["version"]) == ("1", "2")
    assert v1["registered_model_name"] == "churn-bank" and v1["alias"] == "candidate"
    assert registry.version_of(registry.get_alias_version(cfg, "candidate")) == "1"
    assert registry.version_of(registry.get_alias_version(cfg, "challenger")) == "2"


def test_unset_alias_returns_none(world):
    cfg, *_ = world
    assert registry.get_alias_version(cfg, "does-not-exist") is None


def test_alias_loading_reproduces_training_predictions(world):
    cfg, prepared, results, *_ = world
    reset_aliases(cfg)
    X, _ = prepared.xy("valid")
    loaded = registry.load_registered(cfg, alias="candidate")
    np.testing.assert_allclose(
        loaded.predict_proba(X),
        results["hist_gradient_boosting"].pipeline.predict_proba(X),
        atol=1e-9,
    )
    by_version = registry.load_registered(cfg, version="2")
    np.testing.assert_allclose(
        by_version.predict_proba(X),
        results["logistic_regression"].pipeline.predict_proba(X),
        atol=1e-9,
    )


def test_loaded_object_does_not_follow_a_moved_alias(world):
    cfg, prepared, *_ = world
    reset_aliases(cfg)
    X, _ = prepared.xy("valid")
    already_loaded = registry.load_registered(cfg, alias="candidate")
    before = already_loaded.predict_proba(X)
    registry.set_alias(cfg, "candidate", 2)
    np.testing.assert_array_equal(already_loaded.predict_proba(X), before)  # unchanged object
    reloaded = registry.load_registered(cfg, alias="candidate")  # a new load follows the alias
    assert not np.allclose(reloaded.predict_proba(X), before)
    reset_aliases(cfg)


def test_set_alias_rejects_unknown_version(world):
    cfg, *_ = world
    with pytest.raises(RegistryError, match="no version 99"):
        registry.set_alias(cfg, "candidate", 99)


def test_load_registered_unknown_alias_is_a_clear_error(world):
    cfg, *_ = world
    with pytest.raises(RegistryError, match="cannot load"):
        registry.load_registered(cfg, alias="nope")


def test_resolve_current_prefers_champion_then_candidate(world):
    cfg, *_ = world
    reset_aliases(cfg)
    assert registry.version_of(registry.resolve_current(cfg)) == "1"
    registry.set_alias(cfg, "champion", 2)
    assert registry.version_of(registry.resolve_current(cfg)) == "2"
    reset_aliases(cfg)


def test_export_bundle_from_registry_is_complete_and_consistent(world, tmp_path):
    cfg, prepared, results, v1, _ = world
    reset_aliases(cfg)
    out = registry.export_bundle(cfg, "candidate", tmp_path / "bundle")
    bundle = load_bundle(out)
    assert bundle.info["model_version"] == "1" and bundle.info["run_id"] == v1["run_id"]
    assert bundle.info["alias"] == "candidate" and bundle.info["stub"] is False
    assert bundle.info["model_uri"] == "models:/churn-bank/1"
    assert bundle.info["data_sha256"] == prepared.data_sha256
    raw = prepared.split.valid.head(20)
    expected = results["hist_gradient_boosting"].pipeline.predict_proba(
        prepared.contract.parse_features(raw)
    )[:, 1]
    np.testing.assert_allclose(prediction.predict_scores(bundle, raw), expected, atol=1e-9)


def test_export_bundle_unknown_alias_fails(world, tmp_path):
    cfg, *_ = world
    with pytest.raises(RegistryError, match="not set"):
        registry.export_bundle(cfg, "ghost", tmp_path / "b")


def test_registration_record_and_verification_roundtrip(world, tmp_path):
    cfg, prepared, results, v1, _ = world
    reset_aliases(cfg)
    path = registry.write_registration_record(
        tmp_path / "rec.json",
        cfg,
        v1,
        prepared,
        results["hist_gradient_boosting"].pipeline,
        "hist_gradient_boosting",
        0.7,
    )
    rec = json.loads(path.read_text())
    assert rec["version"] == "1" and len(rec["reference_records"]) == 5
    assert rec["data_sha256"] == prepared.data_sha256
    out = registry.verify_registered(cfg, path)
    assert out["ok"] and out["max_abs_diff"] < 1e-6 and not out["alias_moved_since_registration"]


def test_verification_detects_a_moved_alias_and_tampered_expectations(world, tmp_path):
    cfg, prepared, results, v1, _ = world
    reset_aliases(cfg)
    path = registry.write_registration_record(
        tmp_path / "rec.json",
        cfg,
        v1,
        prepared,
        results["hist_gradient_boosting"].pipeline,
        "hist_gradient_boosting",
        0.7,
    )
    registry.set_alias(cfg, "candidate", 2)
    moved = registry.verify_registered(cfg, path)
    assert moved["alias_moved_since_registration"] and not moved["ok"]
    reset_aliases(cfg)
    rec = json.loads(path.read_text())
    rec["reference_records"][0]["expected_churn_probability"] += 0.01
    path.write_text(json.dumps(rec))
    assert not registry.verify_registered(cfg, path)["ok"]


def test_verification_handles_missing_alias(world, tmp_path):
    cfg, prepared, results, v1, _ = world
    path = registry.write_registration_record(
        tmp_path / "rec.json",
        cfg,
        v1,
        prepared,
        results["hist_gradient_boosting"].pipeline,
        "hist_gradient_boosting",
        0.7,
    )
    with pytest.raises(RegistryError, match="not set"):
        registry.verify_registered(cfg, path, alias="ghost")
