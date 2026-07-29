"""Probabilistic market scenarios with honest out-of-sample validation."""

from .backtest import BacktestRecord, aggregate_backtest, walk_forward_backtest
from .models import (
    GBMModel,
    LogLinearModel,
    RegimeSwitchingModel,
    ScenarioPaths,
    StationaryBootstrapModel,
    fit_model,
)

__all__ = [
    "BacktestRecord",
    "GBMModel",
    "LogLinearModel",
    "RegimeSwitchingModel",
    "ScenarioPaths",
    "StationaryBootstrapModel",
    "aggregate_backtest",
    "fit_model",
    "walk_forward_backtest",
]

__version__ = "0.1.0"
