import json
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from bank_churn import bundle as bundle_mod
from bank_churn import training
from bank_churn.bundle import BundleError, build_model_info, load_bundle, save_bundle
from bank_churn.config import ModelSpec


@pytest.fixture()
def trained(bank_config):
    prepared = training.prepare_data(bank_config)
    result = training.fit_candidate(
        ModelSpec("logistic_regression", "logistic_regression", {"max_iter": 500}),
        prepared,
        bank_config,
    )
    return prepared, result


@pytest.fixture()
def saved(trained, bank_config, tmp_path):
    prepared, result = trained
    reg = {"version": "3", "run_id": "abc123", "model_uri": "models:/m/3", "alias": "candidate"}
    info = build_model_info(result, prepared, bank_config, registry=reg)
    return save_bundle(result.pipeline, info, tmp_path / "bundle"), result, prepared


def test_info_contains_the_handoff_fields(saved, bank_config):
    d, _result, prepared = saved
    info = json.loads((d / "model_info.json").read_text())
    for key in (
        "registered_model_name",
        "model_version",
        "run_id",
        "model_uri",
        "alias",
        "feature_columns",
        "positive_class",
        "threshold",
        "validation_metrics",
        "data_sha256",
        "split",
        "git",
        "environment",
        "feature_contract",
        "pipeline_sha256",
    ):
        assert key in info, key
    assert info["registered_model_name"] == "churn-bank"
    assert info["model_version"] == "3" and info["run_id"] == "abc123"
    assert info["feature_columns"] == prepared.contract.feature_columns
    assert info["split"]["allocation_sha256"] == prepared.split.allocation_sha256
    assert info["stub"] is False


def test_bundle_has_exactly_the_two_agreed_files(saved):
    d, _, _ = saved
    assert sorted(p.name for p in d.iterdir()) == ["model_info.json", "pipeline.joblib"]


def test_tampered_pipeline_is_rejected(saved):
    d, _, _ = saved
    with open(d / "pipeline.joblib", "ab") as fh:
        fh.write(b"x")
    with pytest.raises(BundleError, match="does not match"):
        load_bundle(d)
    load_bundle(d, verify=False)  # explicit opt-out still possible


def test_incomplete_bundle_is_rejected(saved):
    d, _, _ = saved
    (d / "model_info.json").unlink()
    with pytest.raises(BundleError, match="incomplete"):
        load_bundle(d)


def test_unsupported_schema_version_is_rejected(saved):
    d, _, _ = saved
    info = json.loads((d / "model_info.json").read_text())
    info["schema_version"] = 99
    (d / "model_info.json").write_text(json.dumps(info))
    with pytest.raises(BundleError, match="schema_version"):
        load_bundle(d)


def test_environment_mismatch_warns_instead_of_failing(saved):
    d, _, _ = saved
    info = json.loads((d / "model_info.json").read_text())
    info["environment"]["packages"]["scikit-learn"] = "0.0.1"
    (d / "model_info.json").write_text(json.dumps(info))
    with pytest.warns(UserWarning, match="scikit-learn"):
        load_bundle(d)
    assert bundle_mod.environment_warnings(info)


def test_bundle_loads_and_predicts_in_a_fresh_process_without_this_package(saved, tmp_path):
    """Container-style check: only joblib + pandas, no bank_churn, no fit, no labels."""
    d, result, prepared = saved
    X, _ = prepared.xy("valid")
    X.head(10).to_csv(tmp_path / "x.csv", index=False)
    script = textwrap.dedent(
        f"""
        import json, sys
        assert "bank_churn" not in sys.modules
        import joblib, pandas as pd
        pipe = joblib.load(r"{d / "pipeline.joblib"}")
        X = pd.read_csv(r"{tmp_path / "x.csv"}")
        print(json.dumps(pipe.predict_proba(X)[:, 1].tolist()))
        assert "bank_churn" not in sys.modules
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    loaded = np.array(json.loads(out.stdout))
    np.testing.assert_allclose(loaded, result.pipeline.predict_proba(X.head(10))[:, 1], atol=1e-6)
