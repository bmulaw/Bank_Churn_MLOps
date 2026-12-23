# TP01 evidence: environment recreation

Procedure (section 4 of the TP01 brief):

1. `uv run bank-churn inspect` -> `reports/data_overview.json`, copied to
   `inspection_before_recreation.json`.
2. Set the environment aside (`mv .venv .venv.bak`; nothing else was touched).
3. `uv sync --locked` rebuilds the environment from `uv.lock` (no new resolution).
4. `uv run bank-churn inspect --out inspection_after_recreation.json`.
5. `uv run bank-churn compare-reports before after` -> `recreation_comparison.json`.

Result: same source SHA-256, identical data statistics, same Python and identical package
versions. Only timestamps differ (ignored by the comparison).

> **Provenance of this evidence.** It was produced in the project's build sandbox
> (Linux, Python 3.12.3). For your own submission, re-run steps 1-5 on your machine and replace
> these files: they must show *your* environment.

What this does **not** prove: a lockfile records package selections, not hardware, OS, or
future training details; and a matching hash proves identical bytes, not correct business data.
