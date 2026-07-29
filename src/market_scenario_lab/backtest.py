"""Walk-forward evaluation that prevents future-data leakage."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from .models import fit_model

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BacktestRecord:
    model: str
    origin: int
    train_observations: int
    horizon: int
    actual_return: float
    q025: float
    q10: float
    q50: float
    q90: float
    q975: float

    @property
    def covered_80(self) -> bool:
        return self.q10 <= self.actual_return <= self.q90

    @property
    def covered_95(self) -> bool:
        return self.q025 <= self.actual_return <= self.q975

    def to_dict(self) -> dict[str, float | int | str | bool]:
        return {
            **asdict(self),
            "covered_80": self.covered_80,
            "covered_95": self.covered_95,
        }


def walk_forward_backtest(
    levels: FloatArray | list[float],
    *,
    model_names: tuple[str, ...],
    minimum_train_observations: int,
    horizon: int,
    step: int,
    scenarios: int,
    seed: int = 42,
) -> list[BacktestRecord]:
    """Refit at every origin using only observations available at that date."""

    values = np.asarray(levels, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("levels must be a finite, positive one-dimensional series")
    if minimum_train_observations < 60:
        raise ValueError("minimum_train_observations must be at least 60")
    if horizon <= 0 or step <= 0:
        raise ValueError("horizon and step must be positive")
    if minimum_train_observations + horizon >= len(values):
        raise ValueError("series is too short for the requested train window and horizon")

    records: list[BacktestRecord] = []
    origins = range(minimum_train_observations - 1, len(values) - horizon, step)
    for origin_number, origin in enumerate(origins):
        training_levels = values[: origin + 1]
        initial_value = float(values[origin])
        actual_return = float(values[origin + horizon] / initial_value - 1.0)

        for model_offset, model_name in enumerate(model_names):
            model = fit_model(model_name, training_levels)
            result = model.simulate(
                initial_value=initial_value,
                horizon=horizon,
                scenarios=scenarios,
                seed=seed + origin_number * len(model_names) + model_offset,
            )
            q025, q10, q50, q90, q975 = np.quantile(
                result.final_returns,
                [0.025, 0.10, 0.50, 0.90, 0.975],
            )
            records.append(
                BacktestRecord(
                    model=model_name,
                    origin=origin,
                    train_observations=len(training_levels),
                    horizon=horizon,
                    actual_return=actual_return,
                    q025=float(q025),
                    q10=float(q10),
                    q50=float(q50),
                    q90=float(q90),
                    q975=float(q975),
                )
            )
    return records


def aggregate_backtest(
    records: list[BacktestRecord],
) -> dict[str, dict[str, float | int]]:
    """Aggregate calibration and median-error metrics by model."""

    if not records:
        raise ValueError("records must not be empty")
    model_names = sorted({record.model for record in records})
    summary: dict[str, dict[str, float | int]] = {}
    for model_name in model_names:
        selected = [record for record in records if record.model == model_name]
        summary[model_name] = {
            "windows": len(selected),
            "coverage_80": float(np.mean([record.covered_80 for record in selected])),
            "coverage_95": float(np.mean([record.covered_95 for record in selected])),
            "median_mae": float(
                np.mean([abs(record.actual_return - record.q50) for record in selected])
            ),
            "average_width_80": float(
                np.mean([record.q90 - record.q10 for record in selected])
            ),
            "average_width_95": float(
                np.mean([record.q975 - record.q025 for record in selected])
            ),
        }
    return summary
