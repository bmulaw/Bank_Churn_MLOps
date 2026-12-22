import numpy as np
import pandas as pd
import pytest

from bank_churn import prediction, training
from bank_churn.bundle import build_model_info, load_bundle, save_bundle
from bank_churn.config import ModelSpec
from bank_churn.stub import make_stub_bundle
from bank_churn.synthetic import make_bank_customers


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


def test_loaded_predictions_match_original(saved, trained):
    d, result, prepared = saved
    bundle = load_bundle(d)
    raw = prepared.split.valid
    X, _ = prepared.xy("valid")
    expected = result.pipeline.predict_proba(X)[:, 1]
    np.testing.assert_allclose(prediction.predict_scores(bundle, raw), expected, atol=1e-12)


def test_predict_frame_has_labels_ids_and_keeps_index(saved):
    d, _, prepared = saved
    bundle = load_bundle(d)
    out = prediction.predict_frame(bundle, prepared.split.valid.head(5))
    assert list(out.columns) == ["customer_id", "churn_probability", "churn_prediction"]
    assert out.index.equals(prepared.split.valid.head(5).index)
    assert set(out.churn_prediction) <= {0, 1}
    expected = (out.churn_probability >= bundle.threshold).astype(int)
    assert out.churn_prediction.tolist() == expected.tolist()
    assert out.attrs["model_version"] == "3"


def test_predict_frame_works_without_id_and_target_columns(saved):
    d, _, prepared = saved
    raw = prepared.split.valid.drop(columns=["customer_id", "churn"]).head(4)
    out = prediction.predict_frame(load_bundle(d), raw)
    assert list(out.columns) == ["churn_probability", "churn_prediction"]


def test_missing_feature_fails_visibly_at_inference(saved):
    d, _, prepared = saved
    raw = prepared.split.valid.drop(columns=["age"]).head(2)
    with pytest.raises(ValueError, match="age"):
        prediction.predict_scores(load_bundle(d), raw)


def test_stub_bundle_is_flagged_and_follows_the_same_contract(bank_config, tmp_path):
    d = make_stub_bundle(bank_config, tmp_path / "stub", n=600)
    b = load_bundle(d)
    assert b.info["stub"] is True and b.info["model_version"] == "stub"
    assert b.info["data_sha256"] == "synthetic-stub"
    assert b.info["feature_columns"] == bank_config.load_contract().feature_columns
    sample = make_bank_customers(5, seed=99).drop(columns=["churn"])
    out = prediction.predict_frame(b, sample)
    assert len(out) == 5 and out.churn_probability.between(0, 1).all()


def test_stub_bundle_is_deterministic(bank_config, tmp_path):
    a = make_stub_bundle(bank_config, tmp_path / "a", n=500, seed=1)
    b = make_stub_bundle(bank_config, tmp_path / "b", n=500, seed=1)
    sample = pd.DataFrame(make_bank_customers(8, seed=4))
    pa = prediction.predict_scores(load_bundle(a), sample)
    pb = prediction.predict_scores(load_bundle(b), sample)
    np.testing.assert_allclose(pa, pb)
