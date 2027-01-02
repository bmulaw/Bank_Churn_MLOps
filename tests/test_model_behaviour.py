import numpy as np
import pytest

from bank_churn import prediction, training
from bank_churn.bundle import build_model_info, load_bundle, save_bundle
from bank_churn.contract import ContractError
from bank_churn.evaluation import positive_scores
from bank_churn.stub import make_stub_bundle
from bank_churn.synthetic import make_bank_customers


@pytest.fixture()
def stub_bundle(bank_config, tmp_path):
    """Build a fresh synthetic model bundle using the exact real format."""
    bundle_dir = make_stub_bundle(bank_config, tmp_path / "stub", n=600, seed=0)
    return load_bundle(bundle_dir)


@pytest.fixture()
def sample_customers():
    """Small batch of unseen synthetic customers (fresh IDs)."""
    return make_bank_customers(n=25, seed=99, start_id=99_000_000)


def test_missing_feature_raises_contract_error(stub_bundle, sample_customers):
    bad_df = sample_customers.drop(columns=["age"])
    with pytest.raises(ContractError, match="age"):
        prediction.predict_scores(stub_bundle, bad_df)


def test_unknown_category_and_missing_value_is_accepted_with_valid_probabilities(
        stub_bundle, sample_customers
):
    unseen_df = sample_customers.copy()
    unseen_df.loc[unseen_df.index[:5], "country"] = "Brazil"
    unseen_df.loc[unseen_df.index[5:8], "gender"] = "Other"
    unseen_df.loc[unseen_df.index[8], "balance"] = np.nan

    scores = prediction.predict_scores(stub_bundle, unseen_df)
    assert scores.shape == (len(unseen_df),)
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_probability_contract(stub_bundle, sample_customers):
    scores = prediction.predict_scores(stub_bundle, sample_customers)

    assert scores.shape == (len(sample_customers),)
    assert np.issubdtype(scores.dtype, np.floating)
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    # Confirm scores align with positive_class=1 inside pipeline.classes_
    X = stub_bundle.contract.parse_features(sample_customers)
    pos_idx = list(stub_bundle.pipeline.classes_).index(stub_bundle.info["positive_class"])
    prob = stub_bundle.pipeline.predict_proba(X)

    assert np.allclose(prob.sum(axis=1), 1.0)
    assert np.allclose(scores, prob[:, pos_idx], atol=1e-12)


def test_save_and_reload_matches_within_tolerance(bank_config, sample_customers, tmp_path):
    prepared = training.prepare_data(bank_config)
    X = prepared.contract.parse_features(sample_customers)
    spec = next(m for m in bank_config.models if m.type == "logistic_regression")
    
    result = training.fit_candidate(spec, prepared, bank_config)
    before = positive_scores(
        result.pipeline, X, prepared.contract.positive_class
    )
    info = build_model_info(result, prepared, bank_config, stub=True)
    bundle_dir = save_bundle(result.pipeline, info, tmp_path / "reloaded_bundle")
    reloaded = load_bundle(bundle_dir)
    after = prediction.predict_scores(reloaded, sample_customers)

    assert np.allclose(before, after, atol=1e-6)


def test_split_has_no_customer_overlap_and_test_is_reserved(bank_config):
    prepared = training.prepare_data(bank_config)

    train_ids = set(prepared.split.frame("train")["customer_id"])
    valid_ids = set(prepared.split.frame("valid")["customer_id"])
    test_ids = set(prepared.split.frame("test")["customer_id"])

    assert train_ids.isdisjoint(valid_ids)
    assert train_ids.isdisjoint(test_ids)
    assert valid_ids.isdisjoint(test_ids)

    with pytest.raises(training.ReservedSplitError):
        prepared.xy("test")


def test_preprocessing_fits_on_training_data_only(bank_config):
    prepared = training.prepare_data(bank_config)
    X_train, _ = prepared.xy("train")
    X_valid, _ = prepared.xy("valid")

    spec = next(m for m in bank_config.models if m.type == "logistic_regression")
    result = training.fit_candidate(spec, prepared, bank_config)
    pipe = result.pipeline

    num_branch = pipe.named_steps["preprocessor"].named_transformers_["num"]
    imputer_before = num_branch.named_steps["imputer"].statistics_.copy()
    scaler_before = num_branch.named_steps["scaler"].mean_.copy()

    # Extreme valid values should have zero effect on fitted statistics
    extreme_valid = X_valid.copy()
    extreme_valid["age"] = 120.0
    extreme_valid["balance"] = 9_999_999.0
    _ = pipe.predict_proba(extreme_valid)

    expected_medians = X_train[prepared.contract.numeric_features].median().to_numpy()
    assert np.allclose(imputer_before, expected_medians)
    assert np.array_equal(imputer_before, num_branch.named_steps["imputer"].statistics_)
    assert np.array_equal(scaler_before, num_branch.named_steps["scaler"].mean_)