"""Command line entry point: ``bank-churn <command>`` (run from the project root)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import inspection, training
from .bundle import BundleError, build_model_info, save_bundle
from .config import ConfigError, TrainConfig
from .contract import ContractError
from .dataset import DataIntegrityError, load_raw, verify_sha256
from .provenance import sha256_file
from .splitting import SplitError
from .stub import make_stub_bundle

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
    print(f"rows={data['dimensions']['rows']} cols={data['dimensions']['columns']} "
          f"churn_rate={data['target']['proportions'].get('1')} "
          f"duplicate_ids={data['duplicate_customer_ids']}")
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
    results = training.run_comparison(cfg, prepared)
    decision = training.select_best(results, cfg)
    paths = training.write_comparison(results, decision, prepared, cfg)
    selected = next(r for r in results if r.name == decision["selected"])
    out = Path(args.out) if args.out else cfg.models_path / "local"
    info = build_model_info(
        selected, prepared, cfg, registry={"version": "local", "run_id": None}
    )
    save_bundle(selected.pipeline, info, out)
    for r in results:
        m = r.metrics
        print(f"{r.name:<24} AP={m['average_precision']:.4f} P={m['precision']:.3f} "
              f"R={m['recall']:.3f} F1={m['f1']:.3f} fit={r.fit_seconds:.2f}s")
    print(f"selected: {decision['selected']} -- {decision['reason']}")
    print(f"reports: {paths['json']}, {paths['csv']}, {paths['note']}")
    print(f"bundle:  {out}")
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
    common.add_argument("--skip-hash-check", action="store_true",
                        help="do not verify the raw CSV SHA-256 (not recommended)")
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

    p = sub.add_parser("train", parents=[common], help="compare candidates, select, save bundle")
    p.add_argument("--out", help="bundle directory (default models/local)")
    p.set_defaults(func=cmd_train)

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
