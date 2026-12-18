"""Command-line interface with CI-friendly exit codes.

Exit codes:
  0  verdict is below the --fail-on threshold (default: DRIFT)
  1  verdict reached the --fail-on threshold (gate the pipeline)
  2  usage / input error (argparse default, missing files, bad CSV)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .data import load_csv
from .monitor import DRIFT, STABLE, WATCH, Thresholds, compare_datasets
from .report import render_json, render_markdown

_SEVERITY = {STABLE: 0, WATCH: 1, DRIFT: 2}


def _num(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:.2f}"
    return f"{value:.4f}"


def _split(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="driftwatch",
        description="Dataset & prediction drift monitor: PSI, KS, "
                    "categorical shift and missing-rate drift from two "
                    "CSVs, with JSON + Markdown reports and CI exit codes.")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser(
        "check", help="compare a reference CSV against a current CSV")
    check.add_argument("--reference", required=True,
                       help="reference (baseline / training) CSV")
    check.add_argument("--current", required=True,
                       help="current (production / scoring) CSV")
    check.add_argument("--out-dir", default="outputs",
                       help="where drift_report.json/.md are written "
                            "(default: outputs)")
    check.add_argument("--bins", type=int, default=10,
                       help="PSI quantile bins for numeric columns "
                            "(default: 10)")
    check.add_argument("--columns", default=None,
                       help="comma-separated subset of columns to compare")
    check.add_argument("--numeric", default=None,
                       help="comma-separated columns to force numeric")
    check.add_argument("--categorical", default=None,
                       help="comma-separated columns to force categorical")
    check.add_argument("--fail-on", choices=["watch", "drift", "never"],
                       default="drift",
                       help="verdict level that exits 1 (default: drift)")
    check.add_argument("--psi-watch", type=float, default=0.10)
    check.add_argument("--psi-drift", type=float, default=0.25)
    check.add_argument("--quiet", action="store_true",
                       help="print only the one-line verdict")

    sample = sub.add_parser(
        "sample", help="write the bundled synthetic example CSVs")
    sample.add_argument("--out-dir", default="examples",
                        help="directory for reference.csv/current.csv "
                             "(default: examples)")
    return parser


def _print_summary(report, out_dir: Path) -> None:
    counts = report.counts()
    print(f"DriftWatch AI: {report.reference_rows} reference rows vs "
          f"{report.current_rows} current rows, "
          f"{len(report.columns)} columns")
    print(f"{'column':<24} {'type':<12} {'verdict':<8} {'score':>6} "
          f"{'PSI':>7}  detail")
    for col in sorted(report.columns, key=lambda c: -c.score):
        m = col.metrics
        if col.kind == "numeric":
            detail = (f"KS D {m.get('ks_statistic', 0):.3f}, mean "
                      f"{_num(m.get('reference_mean', 0))} -> "
                      f"{_num(m.get('current_mean', 0))}")
        else:
            detail = (f"TVD {m.get('total_variation_distance', 0):.3f}, "
                      f"{len(m.get('categories', []))} categories")
        if abs(m.get("missing_delta_pp", 0)) >= 2.0:
            detail += f", missing {m['missing_delta_pp']:+.1f} pp"
        print(f"{col.name:<24} {col.kind:<12} {col.verdict:<8} "
              f"{col.score:>6.1f} {m.get('psi', 0):>7.3f}  {detail}")
    for note in report.schema_notes:
        print(f"note: {note}")
    print(f"Overall: {report.overall_verdict} "
          f"(drift score {report.overall_score:.1f}/100; "
          f"{counts[DRIFT]} DRIFT, {counts[WATCH]} WATCH, "
          f"{counts[STABLE]} STABLE)")
    print(f"Reports: {out_dir / 'drift_report.json'}, "
          f"{out_dir / 'drift_report.md'}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "sample":
        from .sample import generate_sample
        ref, cur = generate_sample(args.out_dir)
        print(f"Synthetic sample written: {ref}, {cur} "
              f"(seeded, labelled synthetic)")
        return 0

    try:
        reference = load_csv(args.reference)
        current = load_csv(args.current)
        thresholds = Thresholds(psi_watch=args.psi_watch,
                                psi_drift=args.psi_drift)
        report = compare_datasets(
            reference, current, bins=args.bins, thresholds=thresholds,
            columns=_split(args.columns),
            force_numeric=_split(args.numeric),
            force_categorical=_split(args.categorical))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "drift_report.json").write_text(
        render_json(report), encoding="utf-8")
    (out_dir / "drift_report.md").write_text(
        render_markdown(report), encoding="utf-8")

    if args.quiet:
        print(f"{report.overall_verdict} "
              f"score={report.overall_score:.1f}")
    else:
        _print_summary(report, out_dir)

    if args.fail_on == "never":
        return 0
    threshold = WATCH if args.fail_on == "watch" else DRIFT
    return 1 if _SEVERITY[report.overall_verdict] >= _SEVERITY[threshold] \
        else 0


if __name__ == "__main__":
    raise SystemExit(main())
