# Registration summary: track, compare and recover experiments

> Fill every `TODO` from **your own** run. Run IDs, URIs and screenshots from another machine are not valid
> evidence. Commands are in `README.md`.

## 1. Commands used

```bash
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts   # terminal 1
uv run bank-churn train --register                                                                                              # terminal 2
uv run bank-churn verify-model                                                                                                  # NEW process
```

## 2. Candidate comparison (screenshot: `TODO evidence/tp03/comparison.png`)

| Run ID | Candidate | Validation AP | Validation recall | Validation F1 | Decision |
|---|---|---:|---:|---:|---|
| 3593f9c5abc24c7b82d49ef8a2397baa | dummy_baseline | 0.204 | 0.0 | 0.796 | reported, never selected |
| 0c27f3133b844c6789d807acc2714be6 | logistic_regression | 0.4991617535067188 | 0.22058823529411764 | 0.325497287522604 | not selected |
| e11b5252f7f14b519024b1094613e748 | random_forest | 0.7090161119897841 | 0.48284313725490197 | 0.5996955859969558 | not selected |
| 9d26240a6fa847efa68066bbb48e0478 | hist_gradient_boosting | 0.7211238525349979 | 0.5122549019607843 | 0.6102189781021898 | selected  |

Selection reason (3-5 sentences, validation only, metric fixed in `configs/train.json` beforehand): TODO.

## 3. Identifiers (copy from the command output and `reports/registration_record.json`)

| Item | Value |
|---|---|
| Source run ID | 9d26240a6fa847efa68066bbb48e0478 |
| Logged model URI | models:/m-d461ef24b5d04f939c1f24d86bab1388 |
| Registered name / version | `churn-bank` / 1 |
| Alias | `candidate` |
| Git commit (and dirty flag) | 31dde071ea2e8e422fca6306067faa0348fde8da |
| Original data SHA-256 | `90f6625c31bdfcb0cde3b94c4f3004e43795e382921d0a5be67c4bd490b38818` |

Screenshots to add: selected run (params, `val_*` metrics, training + validation dataset inputs) and the Registry
page showing `churn-bank`, the version and the `candidate` alias.

## 4. Fresh-process inference and agreement

Command: `uv run bank-churn verify-model` (a new process: it loads `models:/churn-bank@candidate`, never calls
`fit`, and compares with the probabilities recorded at training time). Paste the printed JSON: TODO
(`ok: true`, `max_abs_diff` below the 1e-6 tolerance).

Why this is stronger evidence than predicting again in the training notebook: the notebook still holds the fitted
object in memory, so it proves nothing about what was stored. A new process can only use what the registry and
artifact store actually recorded.

## 5. Restart observation (TODO: record before/after)

Stop the server, restart it from the same project root with the same command, confirm runs, version and alias are
unchanged, then run `verify-model` again. Observation: TODO.

## 6. Questions

- **What do the database and the artifact store each preserve?** The SQLite database keeps metadata: experiments,
  runs, parameters, metrics, tags, dataset records, registered versions and aliases. The artifact store keeps files:
  the logged pipeline, confusion matrix and provenance JSON.
- **If only the database survived?** Runs and versions are listed, but the models cannot be loaded.
  **If only the model files survived?** The files load, but nothing records which run, parameters, data, version or
  alias they belong to.
- **What must a colleague on another machine obtain separately?** Access to the same tracking server or exported
  artifacts, a compatible environment (`uv.lock`), the original CSV (verified by SHA-256) and the project package.
- **Does an already-loaded object change when the alias moves?** No. A new `load_model` call is needed to pick up
  the new version (tested in `tests/test_registry.py`).
- **Does recording a seed guarantee identical results on every machine?** No: library versions, hardware and
  parallelism can change results. The seed plus the lockfile makes them reproducible in the same environment.
- **Can the data be recovered from its hash?** No. The hash identifies bytes; it does not store them.
- **Logging a commit while training uncommitted edits?** The commit then does not describe what ran, so the dirty flag
  is recorded as a tag. Commit before the final comparison runs.
