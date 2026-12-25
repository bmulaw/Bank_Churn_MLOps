import mlflow
import mlflow.sklearn
import numpy as np
import pytest
from helpers import make_test_config
from mlflow import MlflowClient

from bank_churn import training
from bank_churn.tracking import (
    MlflowObserver,
    candidate_params,
    candidate_tags,
    configure_tracking,
)


@pytest.fixture(scope="module")
def tracked(tmp_path_factory):
    cfg = make_test_config(tmp_path_factory.mktemp("tracked"))
    prepared = training.prepare_data(cfg)
    observer = MlflowObserver(cfg)
    results = training.run_comparison(cfg, prepared, observer=observer)
    return cfg, prepared, results, observer


def test_one_run_per_candidate_in_the_named_experiment(tracked):
    cfg, _, results, observer = tracked
    runs = mlflow.search_runs(experiment_names=[cfg.experiment])
    assert len(runs) == len(results) == 4
    assert set(runs["tags.mlflow.runName"]) == {m.name for m in cfg.models}
    assert set(observer.records) == {m.name for m in cfg.models}
    assert all(r["run_id"] and r["model_uri"] for r in observer.records.values())


def test_run_has_required_params_metrics_and_tags(tracked):
    _cfg, prepared, _, observer = tracked
    run = mlflow.get_run(observer.records["random_forest"]["run_id"])
    p, m, t = run.data.params, run.data.metrics, run.data.tags
    assert p["model_type"] == "random_forest" and p["clf_n_estimators"] == "20"
    assert p["split_seed"] == "42" and p["threshold"] == "0.5"
    for key in ("val_average_precision", "val_precision", "val_recall", "val_f1"):
        assert key in m
    assert t["data_sha256"] == prepared.data_sha256
    assert len(t["git_commit"]) >= 7 and t["git_dirty"] in ("True", "False", "None")
    assert t["allocation_sha256"] == prepared.split.allocation_sha256


def test_logged_metrics_equal_the_computed_ones(tracked):
    _, _, results, observer = tracked
    for r in results:
        logged = mlflow.get_run(observer.records[r.name]["run_id"]).data.metrics
        assert logged["val_average_precision"] == pytest.approx(r.metrics["average_precision"])


def test_artifacts_include_confusion_matrix_and_provenance(tracked):
    _, _, _, observer = tracked
    run_id = observer.records["logistic_regression"]["run_id"]
    names = {a.path for a in MlflowClient().list_artifacts(run_id)}
    assert {"validation_confusion_matrix.json", "provenance.json"} <= names
    cm = mlflow.artifacts.load_dict(f"runs:/{run_id}/validation_confusion_matrix.json")
    assert cm["labels"] == [0, 1] and cm["positive_class"] == 1
    prov = mlflow.artifacts.load_dict(f"runs:/{run_id}/provenance.json")
    assert prov["feature_columns"] and prov["split"]["allocation_sha256"]
    assert prov["feature_contract"]["target"]["positive_class"] == 1


def test_training_and_validation_dataset_inputs_have_distinct_contexts(tracked):
    _, _, _, observer = tracked
    run = mlflow.get_run(observer.records["hist_gradient_boosting"]["run_id"])
    inputs = {
        next(t.value for t in d.tags if t.key == "mlflow.data.context"): d.dataset.name
        for d in run.inputs.dataset_inputs
    }
    assert inputs == {"training": "bank_train", "validation": "bank_valid"}


def test_logged_pipeline_reloads_with_identical_predictions(tracked):
    _, prepared, results, observer = tracked
    X, _ = prepared.xy("valid")
    for r in results:
        loaded = mlflow.sklearn.load_model(observer.records[r.name]["model_uri"])
        np.testing.assert_allclose(
            loaded.predict_proba(X), r.pipeline.predict_proba(X), atol=1e-9
        )


def test_logged_model_has_a_signature_on_original_feature_columns(tracked):
    _cfg, prepared, _, observer = tracked
    info = mlflow.models.get_model_info(observer.records["logistic_regression"]["model_uri"])
    names = [c.name for c in info.signature.inputs.inputs]
    assert names == prepared.contract.feature_columns


def test_params_and_tags_helpers(tracked):
    cfg, prepared, results, _ = tracked
    params = candidate_params(results[1], prepared, cfg)
    assert params["model_name"] == "logistic_regression"
    assert all(k.startswith("clf_") or not k.startswith("clf") for k in params)
    assert candidate_tags(prepared, cfg)["positive_class"] == "1"


def test_configure_tracking_is_idempotent_and_uses_local_artifact_dir(tmp_path):
    cfg = make_test_config(tmp_path)
    a = configure_tracking(cfg)
    b = configure_tracking(cfg)
    assert a == b
    exp = mlflow.get_experiment_by_name(cfg.experiment)
    assert exp.artifact_location.endswith("mlartifacts")
