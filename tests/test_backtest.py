import numpy as np
import pytest

from market_scenario_lab.backtest import aggregate_backtest, walk_forward_backtest
from market_scenario_lab.synthetic import synthetic_regime_series


def test_walk_forward_uses_only_data_available_at_each_origin() -> None:
    levels = synthetic_regime_series(years=2, periods_per_year=100, seed=3).to_numpy()
    records = walk_forward_backtest(
        levels,
        model_names=("gbm", "stationary_bootstrap"),
        minimum_train_observations=100,
        horizon=20,
        step=20,
        scenarios=100,
        seed=9,
    )

    assert records
    assert all(record.train_observations == record.origin + 1 for record in records)
    assert all(record.origin + record.horizon < len(levels) for record in records)
    summary = aggregate_backtest(records)
    assert set(summary) == {"gbm", "stationary_bootstrap"}
    assert all(0 <= metrics["coverage_80"] <= 1 for metrics in summary.values())
    assert all(0 <= metrics["coverage_95"] <= 1 for metrics in summary.values())


def test_walk_forward_rejects_impossible_window() -> None:
    levels = np.linspace(100, 120, 100)
    with pytest.raises(ValueError, match="too short"):
        walk_forward_backtest(
            levels,
            model_names=("gbm",),
            minimum_train_observations=80,
            horizon=30,
            step=10,
            scenarios=50,
        )


def test_exactly_one_complete_window() -> None:
    records = walk_forward_backtest(
        np.linspace(100, 120, 80),
        model_names=("gbm",),
        minimum_train_observations=60,
        horizon=20,
        step=10,
        scenarios=100,
    )
    assert len(records) == 1
    assert records[0].origin == 59
