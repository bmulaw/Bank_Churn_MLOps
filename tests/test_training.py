import json

import pandas as pd
import pytest

from bank_churn import training
from bank_churn.config import ModelSpec
from bank_churn.dataset import DataIntegrityError
from bank_churn.training import CandidateResult


@pytest.fixture()
def prepared(bank_config):
    return training.prepare_data(bank_config)


def test_prepare_data_verifies_hash_and_splits(prepared, bank_config):
    assert len(prepared.data_sha256) == 64
    assert prepared.split.counts() == {"train": 480, "valid": 160, "test": 160}


def test_prepare_data_rejects_tampered_csv(bank_config):
    with open(bank_config.data_file, "a", encoding="utf-8") as fh:
        fh.write("\n")
    with pytest.raises(DataIntegrityError):
        training.prepare_data(bank_config)


def test_prepare_data_can_skip_hash_check(bank_config):
    with open(bank_config.data_file, "a", encoding="utf-8") as fh:
        fh.write("\n")
    assert training.prepare_data(bank_config, verify_hash=False).data_sha256


def test_test_split_is_reserved(prepared):
    with pytest.raises(training.ReservedSplitError):
        prepared.xy("test")
    X, y = prepared.xy("test", allow_test=True)
    assert len(X) == len(y) == 160


def test_features_never_contain_id_or_target(prepared):
    X, _ = prepared.xy("train")
    assert "customer_id" not in X.columns and "churn" not in X.columns


def test_comparison_runs_all_models_on_identical_split(bank_config, prepared):
    results = training.run_comparison(bank_config, prepared)
    assert [r.name for r in results] == [m.name for m in bank_config.models]
    assert {r.metrics["n"] for r in results} == {160}
    assert len({r.metrics["positive_rate"] for r in results}) == 1


def test_baseline_ap_equals_prevalence_and_learned_models_beat_it(bank_config, prepared):
    results = {r.name: r for r in training.run_comparison(bank_config, prepared)}
    base = results["dummy_baseline"].metrics
    assert base["average_precision"] == pytest.approx(base["positive_rate"])
    assert base["recall"] == 0.0
    assert results["logistic_regression"].metrics["average_precision"] > base["average_precision"]


def test_each_candidate_has_fresh_preprocessing(bank_config, prepared):
    results = training.run_comparison(bank_config, prepared)
    pres = [id(r.pipeline.named_steps["preprocessor"]) for r in results]
    assert len(set(pres)) == len(pres)


def test_training_is_deterministic(bank_config):
    a = training.run_comparison(bank_config, training.prepare_data(bank_config))
    b = training.run_comparison(bank_config, training.prepare_data(bank_config))
    for x, y in zip(a, b, strict=True):
        assert x.metrics["average_precision"] == y.metrics["average_precision"]


def test_params_are_actual_settings_and_json_safe(bank_config, prepared):
    r = training.fit_candidate(bank_config.model("random_forest"), prepared, bank_config)
    assert r.params["n_estimators"] == 20 and r.params["random_state"] == bank_config.seed
    json.dumps(r.params)


def test_observer_is_called_around_every_candidate(bank_config, prepared):
    events = []

    class Obs:
        def candidate(self, spec):
            from contextlib import contextmanager

            @contextmanager
            def cm():
                events.append(("start", spec.name))
                yield
                events.append(("end", spec.name))

            return cm()

        def record(self, result, prepared):
            events.append(("record", result.name))

    training.run_comparison(bank_config, prepared, observer=Obs())
    assert events[:3] == [
        ("start", "dummy_baseline"),
        ("record", "dummy_baseline"),
        ("end", "dummy_baseline"),
    ]
    assert len(events) == 3 * len(bank_config.models)


# ------------------------------------------------------------ selection rule
def fake(name, type_, ap):
    metrics = {"average_precision": ap}
    return CandidateResult(ModelSpec(name, type_, {}), None, {}, 0.0, metrics)


def test_selects_highest_metric_and_never_the_baseline(bank_config):
    results = [
        fake("dummy_baseline", "dummy", 0.99),
        fake("logistic_regression", "logistic_regression", 0.50),
        fake("random_forest", "random_forest", 0.60),
        fake("hist_gradient_boosting", "hist_gradient_boosting", 0.70),
    ]
    d = training.select_best(results, bank_config)
    assert d["selected"] == "hist_gradient_boosting"
    assert "highest validation" in d["reason"]


def test_close_scores_prefer_the_simpler_model(bank_config):
    results = [
        fake("dummy_baseline", "dummy", 0.2),
        fake("logistic_regression", "logistic_regression", 0.600),
        fake("random_forest", "random_forest", 0.602),
        fake("hist_gradient_boosting", "hist_gradient_boosting", 0.604),
    ]
    d = training.select_best(results, bank_config)  # tolerance 0.005
    assert d["selected"] == "logistic_regression"
    assert d["best_by_metric"] == "hist_gradient_boosting"
    assert "simpler" in d["reason"]
    assert d["tie_group"] == ["hist_gradient_boosting", "logistic_regression", "random_forest"]


def test_just_outside_tolerance_is_not_a_tie(bank_config):
    results = [
        fake("logistic_regression", "logistic_regression", 0.600),
        fake("hist_gradient_boosting", "hist_gradient_boosting", 0.606),
    ]
    assert training.select_best(results, bank_config)["selected"] == "hist_gradient_boosting"


def test_selection_fails_without_valid_learned_model(bank_config):
    with pytest.raises(training.SelectionError):
        training.select_best([fake("dummy_baseline", "dummy", 0.2)], bank_config)
    nan = fake("logistic_regression", "logistic_regression", float("nan"))
    with pytest.raises(training.SelectionError):
        training.select_best([nan], bank_config)


# ------------------------------------------------------------------ reports
def test_write_comparison_creates_machine_readable_outputs(bank_config, prepared, tmp_path):
    results = training.run_comparison(bank_config, prepared)
    decision = training.select_best(results, bank_config)
    paths = training.write_comparison(results, decision, prepared, bank_config)
    payload = json.loads(paths["json"].read_text())
    assert payload["decision"]["selected"] == decision["selected"]
    assert sum(c["selected"] for c in payload["candidates"]) == 1
    assert payload["meta"]["split"]["allocation_sha256"] == prepared.split.allocation_sha256
    table = pd.read_csv(paths["csv"])
    assert len(table) == len(bank_config.models) and "val_average_precision" in table
    note = paths["note"].read_text()
    assert "Criterion chosen in advance" in note and "test split was **not** used" in note
    assert decision["selected"] in note


def test_save_allocation_roundtrip(prepared, tmp_path):
    p = training.save_allocation(prepared.split, tmp_path / "x" / "alloc.csv")
    back = pd.read_csv(p)
    assert len(back) == 800 and set(back["split"]) == {"train", "valid", "test"}
