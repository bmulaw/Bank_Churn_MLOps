import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from bank_churn.config import ConfigError, ModelSpec
from bank_churn.contract import ContractError
from bank_churn.pipeline import build_candidate, build_pipeline, make_classifier
from bank_churn.splitting import split_by_customer
from bank_churn.synthetic import make_bank_customers

LOGREG = ModelSpec("logistic_regression", "logistic_regression", {"max_iter": 500})


@pytest.fixture(scope="module")
def data(contract):
    df = make_bank_customers(1200, seed=21)
    s = split_by_customer(df, contract, seed=42)
    out = {}
    for name in ("train", "valid"):
        f = s.frame(name)
        out[name] = (contract.parse_features(f), contract.encode_target(f["churn"]))
    out["train_raw"] = s.train
    return out


@pytest.fixture()
def fitted(contract, data):
    X, y = data["train"]
    return build_candidate(LOGREG, contract, seed=42).fit(X, y)


def test_builder_returns_unfitted_pipeline(contract):
    pipe = build_candidate(LOGREG, contract, seed=1)
    assert [n for n, _ in pipe.steps] == ["preprocessor", "classifier"]
    with pytest.raises(NotFittedError):
        check_is_fitted(pipe)


def test_each_build_has_fresh_state(contract, data):
    X, y = data["train"]
    a = build_candidate(LOGREG, contract, seed=1)
    b = build_candidate(LOGREG, contract, seed=1)
    assert a is not b and a.named_steps["preprocessor"] is not b.named_steps["preprocessor"]
    a.fit(X, y)
    with pytest.raises(NotFittedError):
        check_is_fitted(b)


def test_one_fit_call_trains_preprocessing_and_classifier(fitted, data):
    X, _ = data["valid"]
    proba = fitted.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_prediction_accepts_unencoded_original_columns(fitted, data, contract):
    X, _ = data["valid"]
    assert list(X.columns) == contract.feature_columns
    assert X["country"].dtype == object  # strings in, no manual encoding
    fitted.predict(X.head(3))


def test_imputer_statistics_come_from_training_data_only(fitted, data, contract):
    X_train, _ = data["train"]
    stats = fitted.named_steps["preprocessor"].named_transformers_["num"]["imputer"].statistics_
    np.testing.assert_allclose(stats, X_train[contract.numeric_features].median().to_numpy())
    X_all = pd.concat([data["train"][0], data["valid"][0]])
    assert not np.allclose(stats, X_all[contract.numeric_features].median().to_numpy())


def test_scaler_statistics_match_training_data(fitted, data, contract):
    X_train, _ = data["train"]
    scaler = fitted.named_steps["preprocessor"].named_transformers_["num"]["scaler"]
    np.testing.assert_allclose(scaler.mean_, X_train[contract.numeric_features].mean().to_numpy())


def test_prediction_does_not_refit_or_change_statistics(fitted, data):
    X, _ = data["valid"]
    imputer = fitted.named_steps["preprocessor"].named_transformers_["num"]["imputer"]
    before = imputer.statistics_.copy()
    fitted.predict_proba(X)
    fitted.predict_proba(X.iloc[:5])
    np.testing.assert_array_equal(imputer.statistics_, before)


def test_missing_numeric_value_follows_median_policy(fitted, data, contract):
    X, _ = data["valid"]
    row = X.head(1).copy()
    row["balance"] = np.nan
    median = (
        fitted.named_steps["preprocessor"]
        .named_transformers_["num"]["imputer"]
        .statistics_[contract.numeric_features.index("balance")]
    )
    filled = row.copy()
    filled["balance"] = median
    np.testing.assert_allclose(fitted.predict_proba(row), fitted.predict_proba(filled))


def test_missing_category_value_is_its_own_level(fitted, data):
    X, _ = data["valid"]
    row = X.head(1).copy()
    row["country"] = np.nan
    assert fitted.predict_proba(row).shape == (1, 2)


def test_unseen_category_is_ignored_not_an_error(fitted, data, contract):
    X, _ = data["valid"]
    row = X.head(1).copy()
    row["country"] = "Atlantis"
    out = fitted.predict_proba(row)
    assert out.shape == (1, 2)
    enc = fitted.named_steps["preprocessor"].named_transformers_["cat"]["encoder"]
    assert "Atlantis" not in enc.categories_[0]


def test_missing_required_column_fails_visibly(fitted, data, contract):
    X, _ = data["valid"]
    broken = X.head(2).drop(columns=["age"])
    with pytest.raises(ValueError):  # sklearn refuses to predict without the column
        fitted.predict_proba(broken)
    with pytest.raises(ContractError, match="age"):  # and the contract names it explicitly
        contract.parse_features(broken)


def test_binary_flags_are_not_scaled(fitted, data, contract):
    X, _ = data["valid"]
    out = fitted.named_steps["preprocessor"].transform(X.head(20))
    n_num = len(contract.numeric_features)
    n_cat = fitted.named_steps["preprocessor"].named_transformers_["cat"]["encoder"].categories_
    start = n_num + sum(len(c) for c in n_cat)
    assert set(np.unique(out[:, start:])) <= {0.0, 1.0}


def test_other_columns_are_dropped(contract, data):
    X, y = data["train"]
    X2 = X.copy()
    X2["customer_id"] = 1
    pipe = build_candidate(LOGREG, contract, seed=1).fit(X2, y)
    assert "customer_id" not in pipe.named_steps["preprocessor"].get_feature_names_out().tolist()


def test_save_and_reload_preserves_predictions(fitted, data, tmp_path):
    X, _ = data["valid"]
    path = tmp_path / "pipeline.joblib"
    joblib.dump(fitted, path)
    loaded = joblib.load(path)
    np.testing.assert_allclose(fitted.predict_proba(X), loaded.predict_proba(X), atol=1e-12)
    np.testing.assert_array_equal(fitted.predict(X), loaded.predict(X))


@pytest.mark.parametrize(
    "type_", ["dummy", "logistic_regression", "random_forest", "hist_gradient_boosting"]
)
def test_every_model_type_builds_fits_and_predicts(type_, contract, data):
    X, y = data["train"]
    params = {"n_estimators": 10} if type_ == "random_forest" else {}
    if type_ == "hist_gradient_boosting":
        params = {"max_iter": 10}
    pipe = build_candidate(ModelSpec(type_, type_, params), contract, seed=3).fit(X, y)
    assert pipe.predict_proba(data["valid"][0]).shape[1] == 2


def test_seed_is_injected_but_params_override(contract):
    clf = make_classifier(ModelSpec("rf", "random_forest", {"n_estimators": 5}), seed=99)
    assert clf.random_state == 99
    clf = make_classifier(ModelSpec("rf", "random_forest", {"random_state": 1}), seed=99)
    assert clf.random_state == 1


def test_invalid_model_parameters_raise_config_error():
    with pytest.raises(ConfigError, match="invalid parameters"):
        make_classifier(ModelSpec("x", "logistic_regression", {"not_a_param": 1}), seed=1)
    with pytest.raises(ConfigError, match="unknown model type"):
        make_classifier(ModelSpec("x", "svm", {}), seed=1)


def test_build_pipeline_takes_any_classifier(contract):
    from sklearn.tree import DecisionTreeClassifier

    assert build_pipeline(DecisionTreeClassifier(), contract).steps[-1][0] == "classifier"
