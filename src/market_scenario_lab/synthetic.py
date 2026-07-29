"""Deterministic synthetic data for offline demonstrations and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_regime_series(
    *,
    years: int = 20,
    periods_per_year: int = 252,
    seed: int = 2026,
    initial_value: float = 100.0,
) -> pd.Series:
    """Generate a two-regime total-return index without pretending it is market data."""

    if years < 2 or periods_per_year < 12 or initial_value <= 0:
        raise ValueError("invalid synthetic-series configuration")
    observations = years * periods_per_year
    rng = np.random.default_rng(seed)
    transition = np.array([[0.985, 0.015], [0.055, 0.945]], dtype=np.float64)
    means = np.array([0.00032, -0.00020], dtype=np.float64)
    volatilities = np.array([0.0080, 0.0210], dtype=np.float64)

    states = np.empty(observations, dtype=np.int64)
    returns = np.empty(observations, dtype=np.float64)
    state = 0
    for index in range(observations):
        state = int(rng.random() >= transition[state, 0])
        states[index] = state
        returns[index] = rng.normal(means[state], volatilities[state])

    levels = initial_value * np.exp(np.cumsum(returns))
    dates = pd.bdate_range(end=pd.Timestamp("2026-07-29"), periods=observations)
    return pd.Series(levels, index=dates, name="synthetic_total_return_index")
