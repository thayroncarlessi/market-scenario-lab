"""Command-line entry points for reproducible demos and official data downloads."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .backtest import aggregate_backtest, walk_forward_backtest
from .data import build_bcb_macro_indices, load_official_index_csv
from .models import ScenarioPaths, fit_model
from .report import generate_html_report
from .synthetic import synthetic_regime_series

MODEL_NAMES = (
    "log_linear",
    "gbm",
    "stationary_bootstrap",
    "regime_switching",
)


def _run_analysis(
    series: pd.Series,
    *,
    title: str,
    output: Path,
    horizon_years: int,
    scenarios: int,
) -> Path:
    periods_per_year = 252
    horizon = horizon_years * periods_per_year
    results: dict[str, ScenarioPaths] = {}
    for offset, model_name in enumerate(MODEL_NAMES):
        model = fit_model(model_name, series.to_numpy(dtype=float))
        results[model_name] = model.simulate(
            initial_value=float(series.iloc[-1]),
            horizon=horizon,
            scenarios=scenarios,
            seed=2026 + offset,
        )

    backtest_records = walk_forward_backtest(
        series.to_numpy(dtype=float),
        model_names=MODEL_NAMES,
        minimum_train_observations=10 * periods_per_year,
        horizon=periods_per_year,
        step=126,
        scenarios=min(scenarios, 1_000),
        seed=1207,
    )
    return generate_html_report(
        title=title,
        series=series,
        scenario_results=results,
        backtest_summary=aggregate_backtest(backtest_records),
        output=output,
    )


def _demo(args: argparse.Namespace) -> int:
    series = synthetic_regime_series(years=20, seed=args.seed)
    output = _run_analysis(
        series,
        title="Twenty-year synthetic regime study",
        output=Path(args.output),
        horizon_years=args.horizon_years,
        scenarios=args.scenarios,
    )
    print(f"Report written to {output}")
    return 0


def _analyze_csv(args: argparse.Namespace) -> int:
    series = load_official_index_csv(
        args.input,
        date_column=args.date_column,
        value_column=args.value_column,
        day_first=args.day_first,
        decimal=args.decimal,
        separator=args.separator,
        thousands=args.thousands,
    )
    output = _run_analysis(
        series,
        title=args.title,
        output=Path(args.output),
        horizon_years=args.horizon_years,
        scenarios=args.scenarios,
    )
    print(f"Report written to {output}")
    return 0


def _fetch_bcb(args: argparse.Namespace) -> int:
    frame = build_bcb_macro_indices(start=args.start, end=args.end)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index_label="date")
    print(f"BCB data written to {output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scenario-lab",
        description="Probabilistic scenarios with walk-forward validation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Generate an offline synthetic report")
    demo.add_argument("--output", default="artifacts/demo-report.html")
    demo.add_argument("--horizon-years", type=int, default=5)
    demo.add_argument("--scenarios", type=int, default=5_000)
    demo.add_argument("--seed", type=int, default=2026)
    demo.set_defaults(handler=_demo)

    analyze = subparsers.add_parser("analyze-csv", help="Analyze an official index CSV")
    analyze.add_argument("--input", required=True)
    analyze.add_argument("--date-column", required=True)
    analyze.add_argument("--value-column", required=True)
    analyze.add_argument("--title", default="Official index scenario study")
    analyze.add_argument("--output", default="artifacts/official-report.html")
    analyze.add_argument("--horizon-years", type=int, default=5)
    analyze.add_argument("--scenarios", type=int, default=10_000)
    analyze.add_argument("--separator", default=";")
    analyze.add_argument("--decimal", default=",")
    analyze.add_argument("--thousands", default=".")
    analyze.add_argument(
        "--day-first",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    analyze.set_defaults(handler=_analyze_csv)

    bcb = subparsers.add_parser("fetch-bcb", help="Fetch official CDI and IPCA series")
    bcb.add_argument("--start", default="2006-01-01")
    bcb.add_argument("--end", default=pd.Timestamp.today().date().isoformat())
    bcb.add_argument("--output", default="data/processed/bcb_macro.csv")
    bcb.set_defaults(handler=_fetch_bcb)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))
