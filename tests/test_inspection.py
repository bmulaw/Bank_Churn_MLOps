import json

import numpy as np
import pandas as pd

from bank_churn import inspection
from bank_churn.synthetic import make_bank_customers


def test_report_has_required_tp01_sections(tmp_path, contract):
    df = make_bank_customers(400, seed=2)
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    r = inspection.build_report(df, csv, contract)
    assert r["data"]["dimensions"] == {"rows": 400, "columns": 12}
    assert set(r["data"]["target"]["counts"]) == {"0", "1"}
    assert abs(sum(r["data"]["target"]["proportions"].values()) - 1) < 1e-4
    assert r["data"]["duplicate_customer_ids"] == 0
    assert "credit_score" in r["data"]["missing_values"]
    assert r["source"]["sha256"] and r["environment"]["python"]


def test_duplicate_ids_are_counted(tmp_path, contract):
    df = make_bank_customers(50, seed=0)
    df.loc[3, "customer_id"] = df.loc[2, "customer_id"]
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    assert inspection.build_report(df, csv, contract)["data"]["duplicate_customer_ids"] == 1


def test_whitespace_values_are_distinguished_from_nulls(tmp_path, contract):
    df = make_bank_customers(50, seed=0).astype({"country": "object"})
    df.loc[0, "country"] = "   "
    df.loc[1, "country"] = ""
    df.loc[2, "country"] = np.nan
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    miss = inspection.build_report(df, csv, contract)["data"]["missing_values"]["country"]
    assert miss["blank_or_whitespace"] == 2
    assert miss["null"] == 1


def test_unknown_category_and_out_of_bounds_are_reported(tmp_path, contract):
    df = make_bank_customers(60, seed=0).astype({"country": "object"})
    df.loc[0, "country"] = "Atlantis"
    df.loc[1, "age"] = 5
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    data = inspection.build_report(df, csv, contract)["data"]
    assert data["categorical_levels"]["country"]["levels_not_in_contract"] == ["Atlantis"]
    assert data["values_outside_contract_bounds"]["age"] == 1


def test_extra_columns_are_listed_as_unused(tmp_path, contract):
    df = make_bank_customers(30, seed=0)
    df["Surname"] = "X"
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    assert inspection.build_report(df, csv, contract)["data"]["roles"]["columns_not_used"] == [
        "Surname"
    ]


def test_inspection_does_not_modify_the_frame(tmp_path, contract):
    df = make_bank_customers(40, seed=0)
    before = df.copy(deep=True)
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    inspection.build_report(df, csv, contract)
    pd.testing.assert_frame_equal(df, before)


def test_save_report_writes_valid_json(tmp_path, contract):
    df = make_bank_customers(40, seed=0)
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)

    out = inspection.save_report(
        inspection.build_report(df, csv, contract), tmp_path / "r" / "o.json"
    )

    assert json.loads(out.read_text())["data"]["dimensions"]["rows"] == 40


def test_compare_reports_same_inputs_are_equal(tmp_path, contract):
    df = make_bank_customers(40, seed=0)
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    a = inspection.build_report(df, csv, contract)
    b = inspection.build_report(df, csv, contract)
    res = inspection.compare_reports(a, b)
    assert res["source_hash_equal"] and res["data_statistics_equal"]
    assert res["identical_environment"]


def test_compare_reports_flags_version_and_data_changes(tmp_path, contract):
    df = make_bank_customers(40, seed=0)
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    a = inspection.build_report(df, csv, contract)
    b = json.loads(json.dumps(a))
    b["environment"]["packages"]["pandas"] = "0.0.1"
    b["data"]["dimensions"]["rows"] = 41
    b["source"]["sha256"] = "0" * 64
    res = inspection.compare_reports(a, b)
    assert not res["identical_environment"] and "pandas" in res["package_differences"]
    assert not res["data_statistics_equal"] and not res["source_hash_equal"]
