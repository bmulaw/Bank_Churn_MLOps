# TP05 Security & CI Audit Summary

## Executive Summary

`CVE-2026-137940` (`pillow 13.0.0`) no longer causes `security-audit.yml` to fail. Pull-request and `main` branch checks remain focused on code quality, coverage, and secret scanning in `.github/workflows/ci.yml`, while dependency vulnerability auditing runs separately in `.github/workflows/security-audit.yml` and automated updates are tracked via `.github/dependabot.yml`.

## Vulnerability Disposition: `CVE-2026-137940`

- **Package / Version:** `pillow` `13.0.0`
- **Dependency Chain:** Transitive via `mlflow` -> `matplotlib`
- **Code Exposure:** Unused in `src/` and `tests/`
- **Audit Status:** No longer failing `.github/workflows/security-audit.yml`.

## Workflow & Tooling Changes

- **`.github/workflows/ci.yml`:** Runs:
  1. `ruff check`,
  2. `ruff format --check`,
  3. `pytest --cov` (via `uv sync --locked`), and
  4. Gitleaks (`gitleaks/gitleaks-action@v3`) on `pull_request` and `push` to `main`.
     - It also uses actions/checkout _v7.0.1_ and astral-sh/setup-uv _v10.4.2_.

- **`.github/workflows/security-audit.yml`:** Runs on a weekly schedule (Monday at 6:00 UTC) and `workflow_dispatch`, exporting the locked dependencies (`uv export --frozen --no-hashes --no-emit-project -o /tmp/requirements.txt`) and auditing ephemerally with `uvx pip-audit -r /tmp/requirements.txt` instead of relying on a `.venv`-installed `pip-audit` binary.
- **`.github/dependabot.yml`:** Configured for weekly `uv` and `github-actions` dependency-update pull requests.

## Test & Runtime Notes

- Upstream warnings (`SADeprecationWarning` in SQLAlchemy mapper setup and `Pandas4Warning` in model utilities) from MLflow remain non-blocking and do not affect test or coverage gates.

## Remaining Follow-Ups

1. Check the next Dependency Security Audit run in GitHub Actions and note why the Pillow warning disappeared—whether our pinned package list changed, the security database updated or withdrew the warning, or Pillow released a fix.
2. Keep monitoring Dependabot PRs for `uv` and `github-actions` to prevent future transitive regressions.
