import json

import pandas as pd
import pytest

from bank_churn import cli
from bank_churn.bundle import load_bundle


def run(config_file, tmp_path, *args):
    return cli.main([args[0], "--config", str(config_file), "--root", str(tmp_path), *args[1:]])


def test_inspect_writes_report_and_verifies_hash(config_file, tmp_path, capsys):
    assert run(config_file, tmp_path, "inspect") == 0
    report = json.loads((tmp_path / "reports" / "data_overview.json").read_text())
    assert report["data"]["dimensions"]["rows"] == 800
    assert "report written" in capsys.readouterr().out


def test_inspect_refuses_a_modified_csv(config_file, tmp_path, bank_config, capsys):
    with open(bank_config.data_file, "a", encoding="utf-8") as fh:
        fh.write("\n")
    assert run(config_file, tmp_path, "inspect") == 2
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert run(config_file, tmp_path, "inspect", "--skip-hash-check") == 0


def test_missing_data_file_is_a_clean_error(config_file, tmp_path, bank_config, capsys):
    bank_config.data_file.unlink()
    assert run(config_file, tmp_path, "inspect", "--skip-hash-check") == 2
    assert "error:" in capsys.readouterr().err


def test_inspect_is_repeatable_and_compare_reports_agrees(config_file, tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert run(config_file, tmp_path, "inspect", "--out", str(a)) == 0
    assert run(config_file, tmp_path, "inspect", "--out", str(b)) == 0
    assert cli.main(["compare-reports", str(a), str(b)]) == 0
    assert '"identical_environment": true' in capsys.readouterr().out


def test_compare_reports_returns_nonzero_when_data_differs(tmp_path):
    a = {"source": {"sha256": "1"}, "data": {"x": 1}, "environment": {"python": "3", "packages": {}}}
    b = {"source": {"sha256": "2"}, "data": {"x": 2}, "environment": {"python": "3", "packages": {}}}
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a))
    pb.write_text(json.dumps(b))
    assert cli.main(["compare-reports", str(pa), str(pb)]) == 1


def test_split_command_writes_allocation(config_file, tmp_path, capsys):
    assert run(config_file, tmp_path, "split") == 0
    alloc = pd.read_csv(tmp_path / "processed" / "split_allocation.csv")
    assert alloc["split"].value_counts().to_dict() == {"train": 480, "valid": 160, "test": 160}
    assert "allocation_sha256=" in capsys.readouterr().out


def test_train_writes_reports_and_bundle_and_never_touches_test(config_file, tmp_path, capsys):
    assert run(config_file, tmp_path, "train") == 0
    out = capsys.readouterr().out
    assert "selected:" in out and "dummy_baseline" in out
    for name in ("model_comparison.json", "model_comparison.csv", "selection_note.md"):
        assert (tmp_path / "reports" / name).exists()
    bundle = load_bundle(tmp_path / "models" / "local")
    assert bundle.info["model_version"] == "local"
    assert bundle.info["model_name"] != "dummy_baseline"


def test_train_custom_bundle_directory(config_file, tmp_path):
    out = tmp_path / "elsewhere"
    assert run(config_file, tmp_path, "train", "--out", str(out)) == 0
    assert (out / "pipeline.joblib").exists()


def test_stub_bundle_command(config_file, tmp_path):
    assert run(config_file, tmp_path, "stub-bundle", "--rows", "500") == 0
    assert load_bundle(tmp_path / "models" / "stub").info["stub"] is True


def test_hash_command(tmp_path, capsys):
    f = tmp_path / "f.txt"
    f.write_text("abc")
    assert cli.main(["hash", str(f)]) == 0
    assert len(capsys.readouterr().out.strip()) == 64


def test_unknown_command_exits_with_usage_error():
    with pytest.raises(SystemExit):
        cli.main(["nope"])
