import numpy as np
import pandas as pd
import pytest

from bank_churn.contract import ContractError, FeatureContract


def valid_frame(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "credit_score": [600, 700, 650][:n],
            "age": [30, 45, 52][:n],
            "tenure": [1, 5, 9][:n],
            "balance": [0.0, 1000.5, 2500.0][:n],
            "products_number": [1, 2, 3][:n],
            "estimated_salary": [50000.0, 60000.0, 70000.0][:n],
            "country": ["France", "Spain", "Germany"][:n],
            "gender": ["Female", "Male", "Female"][:n],
            "credit_card": [1, 0, 1][:n],
            "active_member": [1, 1, 0][:n],
        }
    )


def test_contract_loads_with_expected_roles(contract):
    assert contract.id_column == "customer_id"
    assert contract.target_column == "churn"
    assert contract.positive_class == 1
    assert contract.numeric_features == [
        "credit_score",
        "age",
        "tenure",
        "balance",
        "products_number",
        "estimated_salary",
    ]
    assert contract.categorical_features == ["country", "gender"]
    assert contract.binary_features == ["credit_card", "active_member"]
    assert len(contract.feature_columns) == 10


def test_id_and_target_are_never_features(contract):
    assert contract.id_column not in contract.feature_columns
    assert contract.target_column not in contract.feature_columns


def test_roundtrip_to_dict_from_dict_preserves_features(contract):
    again = FeatureContract.from_dict(
        {
            **contract.to_dict(),
            "target": {**contract.to_dict()["target"]},
        }
    )
    assert again.feature_columns == contract.feature_columns


def test_parse_returns_canonical_column_order_and_drops_extras(contract):
    df = valid_frame()
    df["customer_id"] = [1, 2, 3]
    df["churn"] = [0, 1, 0]
    shuffled = df[list(reversed(df.columns))]
    out = contract.parse_features(shuffled)
    assert list(out.columns) == contract.feature_columns


def test_missing_column_is_a_visible_failure(contract):
    df = valid_frame().drop(columns=["age"])
    with pytest.raises(ContractError, match="age"):
        contract.parse_features(df)


def test_null_value_is_allowed_for_numeric(contract):
    df = valid_frame()
    df.loc[1, "balance"] = np.nan
    out = contract.parse_features(df)
    assert out["balance"].isna().sum() == 1


def test_blank_and_whitespace_strings_become_null(contract):
    df = valid_frame().astype({"balance": "object"})
    df.loc[0, "balance"] = "   "
    df.loc[1, "balance"] = ""
    df.loc[2, "balance"] = "12.5"
    out = contract.parse_features(df)
    assert out["balance"].isna().tolist() == [True, True, False]
    assert out.loc[2, "balance"] == 12.5


def test_malformed_nonblank_numeric_text_raises(contract):
    df = valid_frame().astype({"age": "object"})
    df.loc[0, "age"] = "forty"
    with pytest.raises(ContractError, match="age"):
        contract.parse_features(df)


def test_out_of_range_value_raises_but_can_be_disabled(contract):
    df = valid_frame()
    df.loc[0, "age"] = -5
    with pytest.raises(ContractError, match="below minimum"):
        contract.parse_features(df)
    assert contract.parse_features(df, enforce_bounds=False).loc[0, "age"] == -5


def test_infinite_value_raises(contract):
    df = valid_frame()
    df.loc[0, "balance"] = np.inf
    with pytest.raises(ContractError, match="infinite"):
        contract.parse_features(df)


def test_binary_flag_must_be_zero_or_one(contract):
    df = valid_frame()
    df.loc[0, "credit_card"] = 2
    with pytest.raises(ContractError, match="0/1"):
        contract.parse_features(df)


def test_unknown_category_is_not_rejected_by_parsing(contract):
    df = valid_frame()
    df.loc[0, "country"] = "Atlantis"
    out = contract.parse_features(df)
    assert out.loc[0, "country"] == "Atlantis"


def test_blank_category_becomes_null_and_whitespace_is_stripped(contract):
    df = valid_frame()
    df.loc[0, "country"] = "  "
    df.loc[1, "country"] = " Spain "
    out = contract.parse_features(df)
    assert pd.isna(out.loc[0, "country"])
    assert out.loc[1, "country"] == "Spain"


def test_parse_does_not_mutate_input(contract):
    df = valid_frame()
    before = df.copy(deep=True)
    contract.parse_features(df)
    pd.testing.assert_frame_equal(df, before)


def test_encode_target_maps_ints_and_floats(contract):
    assert contract.encode_target(pd.Series([0, 1, 1])).tolist() == [0, 1, 1]
    assert contract.encode_target(pd.Series([0.0, 1.0])).tolist() == [0, 1]


def test_encode_target_rejects_unknown_label(contract):
    with pytest.raises(ContractError, match="unmapped"):
        contract.encode_target(pd.Series([0, 1, 7]))


def test_definition_rejects_target_as_feature():
    raw = {
        "contract_version": "x",
        "dataset_name": "d",
        "id_column": "id",
        "target": {"column": "y", "positive_class": 1, "mapping": {"0": 0, "1": 1}},
        "features": {"numeric": [{"name": "y"}]},
    }
    with pytest.raises(ContractError, match="never be model features"):
        FeatureContract.from_dict(raw)


def test_definition_rejects_duplicate_features():
    raw = {
        "contract_version": "x",
        "dataset_name": "d",
        "id_column": "id",
        "target": {"column": "y", "positive_class": 1, "mapping": {"0": 0, "1": 1}},
        "features": {"numeric": [{"name": "a"}], "categorical": [{"name": "a"}]},
    }
    with pytest.raises(ContractError, match="duplicate"):
        FeatureContract.from_dict(raw)


def test_definition_rejects_bad_positive_class():
    raw = {
        "contract_version": "x",
        "dataset_name": "d",
        "id_column": "id",
        "target": {"column": "y", "positive_class": 5, "mapping": {"0": 0, "1": 1}},
        "features": {"numeric": [{"name": "a"}]},
    }
    with pytest.raises(ContractError, match="positive_class"):
        FeatureContract.from_dict(raw)
