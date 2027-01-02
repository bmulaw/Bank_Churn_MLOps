"""Command line entry point: ``bank-churn <command>`` (run from the project root)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import inspection, registry, retrain, training
from .bundle import BundleError, build_model_info, save_bundle
from .config import ConfigError, TrainConfig
from .contract import ContractError
from .dataset import DataIntegrityError, load_raw, verify_sha256
from .provenance import sha256_file
from .registry import RegistryError
from .retrain import RetrainError
from .splitting import SplitError
from .stub import make_stub_bundle
from .tracking import MlflowObserver, TrackingUnavailableError, configure_tracking

DEFAULT_CONFIG = "configs/train.json"
USER_ERRORS = (
    ConfigError,
    ContractError,
    DataIntegrityError,
    SplitError,
    BundleError,
    FileNotFoundError,
    training.ReservedSplitError,
    training.SelectionError,
    RegistryError,
    RetrainError,
    TrackingUnavailableError,
)


def _config(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig.load(args.config, root=args.root)


# ----------------------------------------------------------------- commands
def cmd_inspect(args: argparse.Namespace) -> int:
    cfg = _config(args)
    contract = cfg.load_contract()
    expected = None if args.skip_hash_check else cfg.expected_sha256
    sha = verify_sha256(cfg.data_file, expected)
    df = load_raw(cfg.data_file, contract)
    report = inspection.build_report(df, cfg.data_file, contract, source_sha256=sha)
    out = Path(args.out) if args.out else cfg.reports / "data_overview.json"
    inspection.save_report(report, out)
    data = report["data"]
    print(
        f"rows={data['dimensions']['rows']} cols={data['dimensions']['columns']} "
        f"churn_rate={data['target']['proportions'].get('1')} "
        f"duplicate_ids={data['duplicate_customer_ids']}"
    )
    print(f"sha256={sha}")
    print(f"report written to {out}")
    return 0


def cmd_compare_reports(args: argparse.Namespace) -> int:
    before = json.loads(Path(args.before).read_text(encoding="utf-8"))
    after = json.loads(Path(args.after).read_text(encoding="utf-8"))
    result = inspection.compare_reports(before, after)
    print(json.dumps(result, indent=2))
    return 0 if result["source_hash_equal"] and result["data_statistics_equal"] else 1


def cmd_split(args: argparse.Namespace) -> int:
    cfg = _config(args)
    prepared = training.prepare_data(cfg, verify_hash=not args.skip_hash_check)
    path = training.save_allocation(prepared.split, cfg.processed / "split_allocation.csv")
    print(f"counts={prepared.split.counts()} seed={cfg.seed}")
    print(f"allocation_sha256={prepared.split.allocation_sha256}")
    print(f"allocation written to {path}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _config(args)
    prepared = training.prepare_data(cfg, verify_hash=not args.skip_hash_check)
    training.save_allocation(prepared.split, cfg.processed / "split_allocation.csv")
    observer = MlflowObserver(cfg, args.tracking_uri) if (args.track or args.register) else None
    results = training.run_comparison(cfg, prepared, observer=observer)
    decision = training.select_best(results, cfg)
    paths = training.write_comparison(results, decision, prepared, cfg)
    selected = next(r for r in results if r.name == decision["selected"])
    registry_info: dict = {"version": "local", "run_id": None}
    if args.register:
        rec = observer.records[selected.name]
        registry_info = registry.register_and_alias(
            cfg,
            rec["model_uri"],
            rec["run_id"],
            tags={"data_sha256": prepared.data_sha256, "model_name": selected.name},
        )
        registry.write_registration_record(
            cfg.reports / "registration_record.json",
            cfg,
            registry_info,
            prepared,
            selected.pipeline,
            selected.name,
            selected.metrics[cfg.primary_metric],
        )
    out = Path(args.out) if args.out else cfg.models_path / "local"
    info = build_model_info(selected, prepared, cfg, registry=registry_info)
    save_bundle(selected.pipeline, info, out)
    for r in results:
        m = r.metrics
        run = f" run={observer.records[r.name]['run_id']}" if observer else ""
        print(
            f"{r.name:<24} AP={m['average_precision']:.4f} P={m['precision']:.3f} "
            f"R={m['recall']:.3f} F1={m['f1']:.3f} fit={r.fit_seconds:.2f}s{run}"
        )
    print(f"selected: {decision['selected']} -- {decision['reason']}")
    if args.register:
        print(
            f"registered: {registry_info['registered_model_name']} v{registry_info['version']} "
            f"alias={registry_info['alias']} run_id={registry_info['run_id']}"
        )
        print(f"model_uri: {registry_info['model_uri']}")
    print(f"reports: {paths['json']}, {paths['csv']}, {paths['note']}")
    print(f"bundle:  {out}")
    return 0


def cmd_export_bundle(args: argparse.Namespace) -> int:
    cfg = _config(args)
    configure_tracking(cfg, args.tracking_uri)
    out = registry.export_bundle(
        cfg, args.alias or cfg.candidate_alias, args.out or cfg.models_path / "bundle"
    )
    print(f"bundle exported to {out}")
    return 0


def cmd_verify_model(args: argparse.Namespace) -> int:
    """Run this in a NEW process: loads by alias, never fits, compares recorded predictions."""
    cfg = _config(args)
    configure_tracking(cfg, args.tracking_uri)
    record = args.record or cfg.reports / "registration_record.json"
    result = registry.verify_registered(cfg, record, alias=args.alias, atol=args.atol)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def cmd_set_alias(args: argparse.Namespace) -> int:
    cfg = _config(args)
    configure_tracking(cfg, args.tracking_uri)
    registry.set_alias(cfg, args.alias, args.version)
    print(f"{cfg.registered_model_name}@{args.alias} -> version {args.version}")
    return 0


def cmd_retrain(args: argparse.Namespace) -> int:
    cfg = _config(args)
    report = retrain.retrain(
        cfg,
        new_data_path=args.new_data,
        model=args.model,
        reason=args.reason,
        tracking_uri=args.tracking_uri,
        skip_hash_check=args.skip_hash_check,
        report_path=args.report,
    )
    print(
        f"candidate: v{report['candidate']['version']} ({report['candidate']['model_name']}) "
        f"run_id={report['candidate']['run_id']}"
    )
    print(f"current:   v{report['current']['version']}")
    print(
        f"validation {report['primary_metric']}: current="
        f"{report['current']['metrics'][report['primary_metric']]:.4f} candidate="
        f"{report['candidate']['metrics'][report['primary_metric']]:.4f} "
        f"delta={report['primary_metric_delta']:+.4f}"
    )
    print(f"report: {report['report_path']}  (promotion is NOT done here: see the gate)")
    return 0


def cmd_stub_bundle(args: argparse.Namespace) -> int:
    cfg = _config(args)
    out = make_stub_bundle(cfg, args.out or cfg.models_path / "stub", n=args.rows, seed=args.seed)
    print(f"stub bundle (synthetic data, NOT a real model) written to {out}")
    return 0


def cmd_hash(args: argparse.Namespace) -> int:
    print(sha256_file(args.path))
    return 0


# ------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bank-churn", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=DEFAULT_CONFIG, help="training config JSON")
    common.add_argument("--root", default=".", help="project root for relative paths")
    common.add_argument(
        "--skip-hash-check",
        action="store_true",
        help="do not verify the raw CSV SHA-256 (not recommended)",
    )
    tracking = argparse.ArgumentParser(add_help=False)
    tracking.add_argument("--tracking-uri", help="override the MLflow tracking URI from the config")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", parents=[common], help="TP01: write the data inspection report")
    p.add_argument("--out", help="report path (default reports/data_overview.json)")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("compare-reports", help="compare two inspection reports (env recreation)")
    p.add_argument("before")
    p.add_argument("after")
    p.set_defaults(func=cmd_compare_reports)

    p = sub.add_parser("split", parents=[common], help="write the customer->split allocation")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser(
        "train", parents=[common, tracking], help="compare candidates, select, save bundle"
    )
    p.add_argument("--out", help="bundle directory (default models/local)")
    p.add_argument("--track", action="store_true", help="log every candidate to MLflow")
    p.add_argument(
        "--register",
        action="store_true",
        help="register the selected model and set the candidate alias (implies --track)",
    )
    p.set_defaults(func=cmd_train)

    p = sub.add_parser(
        "export-bundle",
        parents=[common, tracking],
        help="write pipeline.joblib + model_info.json for a registry alias",
    )
    p.add_argument("--alias", help="alias to export (default: candidate)")
    p.add_argument("--out", help="bundle directory (default models/bundle)")
    p.set_defaults(func=cmd_export_bundle)

    p = sub.add_parser(
        "verify-model",
        parents=[common, tracking],
        help="fresh-process check of the registered model against recorded output",
    )
    p.add_argument(
        "--record", help="registration record (default reports/registration_record.json)"
    )
    p.add_argument("--alias")
    p.add_argument("--atol", type=float, default=1e-6)
    p.set_defaults(func=cmd_verify_model)

    p = sub.add_parser("set-alias", parents=[common, tracking], help="point an alias at a version")
    p.add_argument("--alias", required=True)
    p.add_argument("--version", required=True)
    p.set_defaults(func=cmd_set_alias)

    p = sub.add_parser(
        "retrain",
        parents=[common, tracking],
        help="train the next candidate version (drift trigger entry point)",
    )
    p.add_argument("--new-data", help="CSV of new labelled customers with FRESH customer ids")
    p.add_argument("--model", help="model name/type to retrain (default: the current model's)")
    p.add_argument("--reason", default="manual", help="e.g. drift:age (recorded in MLflow)")
    p.add_argument("--report", help="report path (default reports/retrain_report.json)")
    p.set_defaults(func=cmd_retrain)

    p = sub.add_parser("stub-bundle", parents=[common], help="synthetic bundle for B and C")
    p.add_argument("--out", help="bundle directory (default models/stub)")
    p.add_argument("--rows", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_stub_bundle)

    p = sub.add_parser("hash", help="print the SHA-256 of a file")
    p.add_argument("path")
    p.set_defaults(func=cmd_hash)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except USER_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
