from pathlib import Path

from market_scenario_lab.backtest import aggregate_backtest, walk_forward_backtest
from market_scenario_lab.models import fit_model
from market_scenario_lab.report import endpoint_summary, generate_html_report
from market_scenario_lab.synthetic import synthetic_regime_series


def test_report_is_self_contained_and_reader_facing(tmp_path: Path) -> None:
    series = synthetic_regime_series(years=2, periods_per_year=100, seed=11)
    model_names = ("gbm", "stationary_bootstrap")
    results = {
        name: fit_model(name, series.to_numpy()).simulate(
            initial_value=float(series.iloc[-1]),
            horizon=30,
            scenarios=200,
            seed=20 + offset,
        )
        for offset, name in enumerate(model_names)
    }
    records = walk_forward_backtest(
        series.to_numpy(),
        model_names=model_names,
        minimum_train_observations=100,
        horizon=20,
        step=20,
        scenarios=100,
    )
    output = generate_html_report(
        title="Test scenario report",
        series=series,
        scenario_results=results,
        backtest_summary=aggregate_backtest(records),
        output=tmp_path / "report.html",
    )
    html = output.read_text()
    assert "<svg" in html
    assert "Walk-forward calibration" in html
    assert "does not claim to know the future price" in html


def test_endpoint_summary_has_ordered_quantiles() -> None:
    series = synthetic_regime_series(years=2, periods_per_year=100)
    result = fit_model("gbm", series.to_numpy()).simulate(
        initial_value=100,
        horizon=20,
        scenarios=200,
        seed=1,
    )
    summary = endpoint_summary(result)
    assert summary["q05"] <= summary["q25"] <= summary["q50"]
    assert summary["q50"] <= summary["q75"] <= summary["q95"]
