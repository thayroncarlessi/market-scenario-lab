"""Transparent scenario models with a common simulation interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _validated_levels(levels: FloatArray | list[float]) -> FloatArray:
    values = np.asarray(levels, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("levels must be one-dimensional")
    if len(values) < 60:
        raise ValueError("at least 60 level observations are required")
    if not np.all(np.isfinite(values)):
        raise ValueError("levels must contain only finite values")
    if np.any(values <= 0):
        raise ValueError("levels must be strictly positive")
    return values


def _validated_simulation(horizon: int, scenarios: int) -> None:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    if isinstance(scenarios, bool) or not isinstance(scenarios, int) or scenarios < 2:
        raise ValueError("scenarios must be an integer of at least 2")


def _wealth_paths(
    initial_value: float,
    log_returns: FloatArray,
) -> FloatArray:
    cumulative = np.cumsum(log_returns, axis=1)
    simulated = initial_value * np.exp(cumulative)
    initial_column = np.full((len(log_returns), 1), initial_value, dtype=np.float64)
    return np.concatenate((initial_column, simulated), axis=1)


@dataclass(frozen=True, slots=True)
class ScenarioPaths:
    """Simulated wealth paths and the model that produced them."""

    model: str
    values: FloatArray

    @property
    def final_values(self) -> FloatArray:
        return self.values[:, -1]

    @property
    def initial_value(self) -> float:
        return float(self.values[0, 0])

    @property
    def final_returns(self) -> FloatArray:
        return self.final_values / self.initial_value - 1.0


class ScenarioModel(Protocol):
    """Minimal interface shared by all scenario models."""

    name: str

    def fit(self, levels: FloatArray | list[float]) -> ScenarioModel: ...

    def simulate(
        self,
        *,
        initial_value: float,
        horizon: int,
        scenarios: int,
        seed: int,
    ) -> ScenarioPaths: ...


class LogLinearModel:
    """Log-level trend with residual innovations.

    This is intentionally a baseline. It tests whether more realistic models
    add value beyond extrapolating the historical log-wealth trend.
    """

    name = "log_linear"

    def __init__(self) -> None:
        self.slope: float | None = None
        self.innovation_volatility: float | None = None

    def fit(self, levels: FloatArray | list[float]) -> LogLinearModel:
        values = _validated_levels(levels)
        time = np.arange(len(values), dtype=np.float64)
        slope, intercept = np.polyfit(time, np.log(values), 1)
        residuals = np.log(values) - (intercept + slope * time)
        innovations = np.diff(residuals)
        volatility = float(np.std(innovations, ddof=1))
        self.slope = float(slope)
        self.innovation_volatility = max(volatility, 1e-12)
        return self

    def simulate(
        self,
        *,
        initial_value: float,
        horizon: int,
        scenarios: int,
        seed: int,
    ) -> ScenarioPaths:
        _validated_simulation(horizon, scenarios)
        if self.slope is None or self.innovation_volatility is None:
            raise RuntimeError("model must be fitted before simulation")
        if not np.isfinite(initial_value) or initial_value <= 0:
            raise ValueError("initial_value must be finite and positive")
        rng = np.random.default_rng(seed)
        innovations = rng.normal(
            loc=self.slope,
            scale=self.innovation_volatility,
            size=(scenarios, horizon),
        )
        return ScenarioPaths(self.name, _wealth_paths(initial_value, innovations))


class GBMModel:
    """Geometric Brownian Motion calibrated to historical log returns."""

    name = "gbm"

    def __init__(self) -> None:
        self.mean_log_return: float | None = None
        self.volatility: float | None = None

    def fit(self, levels: FloatArray | list[float]) -> GBMModel:
        values = _validated_levels(levels)
        log_returns = np.diff(np.log(values))
        self.mean_log_return = float(np.mean(log_returns))
        self.volatility = max(float(np.std(log_returns, ddof=1)), 1e-12)
        return self

    def simulate(
        self,
        *,
        initial_value: float,
        horizon: int,
        scenarios: int,
        seed: int,
    ) -> ScenarioPaths:
        _validated_simulation(horizon, scenarios)
        if self.mean_log_return is None or self.volatility is None:
            raise RuntimeError("model must be fitted before simulation")
        if not np.isfinite(initial_value) or initial_value <= 0:
            raise ValueError("initial_value must be finite and positive")
        rng = np.random.default_rng(seed)
        log_returns = rng.normal(
            loc=self.mean_log_return,
            scale=self.volatility,
            size=(scenarios, horizon),
        )
        return ScenarioPaths(self.name, _wealth_paths(initial_value, log_returns))


class StationaryBootstrapModel:
    """Stationary block bootstrap preserving short-run return dependence."""

    name = "stationary_bootstrap"

    def __init__(self, expected_block_length: int = 21) -> None:
        if expected_block_length < 2:
            raise ValueError("expected_block_length must be at least 2")
        self.expected_block_length = expected_block_length
        self.log_returns: FloatArray | None = None

    def fit(self, levels: FloatArray | list[float]) -> StationaryBootstrapModel:
        values = _validated_levels(levels)
        self.log_returns = np.diff(np.log(values))
        return self

    def simulate(
        self,
        *,
        initial_value: float,
        horizon: int,
        scenarios: int,
        seed: int,
    ) -> ScenarioPaths:
        _validated_simulation(horizon, scenarios)
        if self.log_returns is None:
            raise RuntimeError("model must be fitted before simulation")
        if not np.isfinite(initial_value) or initial_value <= 0:
            raise ValueError("initial_value must be finite and positive")

        rng = np.random.default_rng(seed)
        sample_size = len(self.log_returns)
        indices = rng.integers(0, sample_size, size=scenarios)
        simulated = np.empty((scenarios, horizon), dtype=np.float64)
        restart_probability = 1.0 / self.expected_block_length

        for step in range(horizon):
            simulated[:, step] = self.log_returns[indices]
            restart = rng.random(scenarios) < restart_probability
            new_starts = rng.integers(0, sample_size, size=scenarios)
            indices = np.where(restart, new_starts, (indices + 1) % sample_size)

        return ScenarioPaths(self.name, _wealth_paths(initial_value, simulated))


class RegimeSwitchingModel:
    """Two-state Markov model estimated from rolling realized volatility."""

    name = "regime_switching"

    def __init__(self, volatility_window: int = 21) -> None:
        if volatility_window < 5:
            raise ValueError("volatility_window must be at least 5")
        self.volatility_window = volatility_window
        self.transition_matrix: FloatArray | None = None
        self.means: FloatArray | None = None
        self.volatilities: FloatArray | None = None
        self.current_state: int | None = None

    def fit(self, levels: FloatArray | list[float]) -> RegimeSwitchingModel:
        values = _validated_levels(levels)
        returns = np.diff(np.log(values))
        window = self.volatility_window
        if len(returns) <= window:
            raise ValueError("not enough observations for the volatility window")

        windows = np.lib.stride_tricks.sliding_window_view(returns, window)
        rolling_volatility = np.std(windows, axis=1, ddof=1)
        aligned_returns = returns[window - 1 :]
        threshold = float(np.median(rolling_volatility))
        states = (rolling_volatility > threshold).astype(np.int64)

        counts = np.ones((2, 2), dtype=np.float64)
        for previous, current in zip(states[:-1], states[1:], strict=True):
            counts[previous, current] += 1.0
        transition_matrix = counts / counts.sum(axis=1, keepdims=True)

        global_mean = float(np.mean(aligned_returns))
        global_volatility = max(float(np.std(aligned_returns, ddof=1)), 1e-12)
        means = np.empty(2, dtype=np.float64)
        volatilities = np.empty(2, dtype=np.float64)
        for state in (0, 1):
            state_returns = aligned_returns[states == state]
            means[state] = (
                float(np.mean(state_returns)) if len(state_returns) >= 2 else global_mean
            )
            volatilities[state] = (
                max(float(np.std(state_returns, ddof=1)), 1e-12)
                if len(state_returns) >= 2
                else global_volatility
            )

        self.transition_matrix = transition_matrix
        self.means = means
        self.volatilities = volatilities
        self.current_state = int(states[-1])
        return self

    def simulate(
        self,
        *,
        initial_value: float,
        horizon: int,
        scenarios: int,
        seed: int,
    ) -> ScenarioPaths:
        _validated_simulation(horizon, scenarios)
        if (
            self.transition_matrix is None
            or self.means is None
            or self.volatilities is None
            or self.current_state is None
        ):
            raise RuntimeError("model must be fitted before simulation")
        if not np.isfinite(initial_value) or initial_value <= 0:
            raise ValueError("initial_value must be finite and positive")

        rng = np.random.default_rng(seed)
        states = np.full(scenarios, self.current_state, dtype=np.int64)
        simulated = np.empty((scenarios, horizon), dtype=np.float64)

        for step in range(horizon):
            probability_low = self.transition_matrix[states, 0]
            states = (rng.random(scenarios) >= probability_low).astype(np.int64)
            simulated[:, step] = rng.normal(
                loc=self.means[states],
                scale=self.volatilities[states],
            )

        return ScenarioPaths(self.name, _wealth_paths(initial_value, simulated))


def fit_model(name: str, levels: FloatArray | list[float]) -> ScenarioModel:
    """Fit one of the supported transparent scenario models."""

    model_by_name: dict[str, ScenarioModel] = {
        "log_linear": LogLinearModel(),
        "gbm": GBMModel(),
        "stationary_bootstrap": StationaryBootstrapModel(),
        "regime_switching": RegimeSwitchingModel(),
    }
    try:
        model = model_by_name[name]
    except KeyError as exc:
        supported = ", ".join(model_by_name)
        raise ValueError(f"unknown model {name!r}; choose from {supported}") from exc
    return model.fit(levels)
