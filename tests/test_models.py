import numpy as np
import pytest

from market_scenario_lab.models import (
    GBMModel,
    LogLinearModel,
    RegimeSwitchingModel,
    StationaryBootstrapModel,
    fit_model,
)
from market_scenario_lab.synthetic import synthetic_regime_series


@pytest.fixture
def levels() -> np.ndarray:
    return synthetic_regime_series(years=3, seed=7).to_numpy()


@pytest.mark.parametrize(
    "model",
    [
        LogLinearModel(),
        GBMModel(),
        StationaryBootstrapModel(expected_block_length=10),
        RegimeSwitchingModel(volatility_window=15),
    ],
)
def test_models_produce_reproducible_positive_paths(model: object, levels: np.ndarray) -> None:
    fitted = model.fit(levels)  # type: ignore[attr-defined]
    first = fitted.simulate(initial_value=100, horizon=30, scenarios=200, seed=42)
    second = fitted.simulate(initial_value=100, horizon=30, scenarios=200, seed=42)

    assert first.values.shape == (200, 31)
    assert np.array_equal(first.values, second.values)
    assert np.all(first.values > 0)
    assert np.all(first.values[:, 0] == 100)


def test_regime_model_estimates_valid_transition_matrix(levels: np.ndarray) -> None:
    model = RegimeSwitchingModel().fit(levels)
    assert model.transition_matrix is not None
    assert np.allclose(model.transition_matrix.sum(axis=1), 1.0)
    assert model.volatilities is not None
    assert model.volatilities[1] > model.volatilities[0]


def test_unknown_model_is_rejected(levels: np.ndarray) -> None:
    with pytest.raises(ValueError, match="unknown model"):
        fit_model("oracle", levels)


@pytest.mark.parametrize(
    "bad_levels",
    [
        [100.0] * 59,
        [100.0] * 59 + [0.0],
        [100.0] * 59 + [float("nan")],
    ],
)
def test_models_reject_invalid_levels(bad_levels: list[float]) -> None:
    with pytest.raises(ValueError):
        GBMModel().fit(bad_levels)
