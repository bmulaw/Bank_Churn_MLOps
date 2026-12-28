# Shortcuts for running the workflow. Run from the project root. Requires uv.
CONFIG ?= configs/train.json
SERVER_URL ?= http://127.0.0.1:5000

.PHONY: sync test lint inspect split train stub server register verify export retrain

sync:      ## recreate the environment exactly from uv.lock
	uv sync --locked
test:
	uv run pytest
lint:
	uv run ruff check src tests
inspect:   ## TP01 report -> reports/data_overview.json
	uv run bank-churn inspect --config $(CONFIG)
split:
	uv run bank-churn split --config $(CONFIG)
train:     ## compare candidates locally (no MLflow)
	uv run bank-churn train --config $(CONFIG)
stub:      ## synthetic bundle so other team members can start (NOT a real model)
	uv run bank-churn stub-bundle --config $(CONFIG)
server:    ## terminal 1: MLflow server (keep it running)
	uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
register:  ## terminal 2: tracked training + registry version + candidate alias
	uv run bank-churn train --config $(CONFIG) --register
verify:    ## fresh process: load models:/churn-bank@candidate and compare predictions
	uv run bank-churn verify-model --config $(CONFIG)
export:    ## write models/bundle (pipeline.joblib + model_info.json)
	uv run bank-churn export-bundle --config $(CONFIG)
retrain:   ## usage: make retrain NEW=path/to/new.csv REASON=drift:age
	uv run bank-churn retrain --config $(CONFIG) --new-data $(NEW) --reason $(REASON)
