"""Self-contained HTML reports with no JavaScript or charting dependency."""

from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from .models import ScenarioPaths


def endpoint_summary(paths: ScenarioPaths) -> dict[str, float]:
    """Reader-facing endpoint statistics for one scenario model."""

    final_returns = paths.final_returns
    q05, q25, q50, q75, q95 = np.quantile(
        final_returns,
        [0.05, 0.25, 0.50, 0.75, 0.95],
    )
    losses = -final_returns
    var_95 = float(np.quantile(losses, 0.95))
    expected_shortfall = float(np.mean(losses[losses >= var_95]))
    return {
        "q05": float(q05),
        "q25": float(q25),
        "q50": float(q50),
        "q75": float(q75),
        "q95": float(q95),
        "probability_of_loss": float(np.mean(final_returns < 0)),
        "value_at_risk_95": var_95,
        "expected_shortfall_95": expected_shortfall,
    }


def _polyline(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def fan_chart_svg(paths: ScenarioPaths, *, width: int = 760, height: int = 300) -> str:
    """Render 5–95 and 25–75 percentile bands as accessible inline SVG."""

    values = paths.values
    max_points = 80
    indices = np.unique(np.linspace(0, values.shape[1] - 1, max_points).astype(int))
    q05, q25, q50, q75, q95 = np.quantile(
        values[:, indices],
        [0.05, 0.25, 0.50, 0.75, 0.95],
        axis=0,
    )
    chart_left, chart_right = 48.0, width - 18.0
    chart_top, chart_bottom = 18.0, height - 38.0
    y_min = float(np.min(q05))
    y_max = float(np.max(q95))
    y_span = max(y_max - y_min, 1e-12)

    def x_position(index: int) -> float:
        return chart_left + (chart_right - chart_left) * index / max(len(indices) - 1, 1)

    def y_position(value: float) -> float:
        return chart_bottom - (chart_bottom - chart_top) * (value - y_min) / y_span

    x_values = [x_position(index) for index in range(len(indices))]
    outer = list(zip(x_values, [y_position(value) for value in q95], strict=True))
    outer += list(
        reversed(list(zip(x_values, [y_position(value) for value in q05], strict=True)))
    )
    inner = list(zip(x_values, [y_position(value) for value in q75], strict=True))
    inner += list(
        reversed(list(zip(x_values, [y_position(value) for value in q25], strict=True)))
    )
    median = list(zip(x_values, [y_position(value) for value in q50], strict=True))
    model_label = escape(paths.model.replace("_", " ").title())
    return f"""
    <svg viewBox="0 0 {width} {height}" role="img"
         aria-label="{model_label} simulated percentile fan">
      <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#0d1726"/>
      <line x1="{chart_left}" y1="{chart_bottom}" x2="{chart_right}" y2="{chart_bottom}"
            stroke="#516176" stroke-width="1"/>
      <line x1="{chart_left}" y1="{chart_top}" x2="{chart_left}" y2="{chart_bottom}"
            stroke="#516176" stroke-width="1"/>
      <polygon points="{_polyline(outer)}" fill="#2f81f7" fill-opacity="0.18"/>
      <polygon points="{_polyline(inner)}" fill="#2f81f7" fill-opacity="0.34"/>
      <polyline points="{_polyline(median)}" fill="none" stroke="#7ee787"
                stroke-width="2.5"/>
      <text x="{chart_left}" y="{height - 12}" fill="#8b9bb0" font-size="12">Today</text>
      <text x="{chart_right - 70}" y="{height - 12}" fill="#8b9bb0"
            font-size="12">Horizon</text>
      <text x="{chart_left + 8}" y="{chart_top + 16}" fill="#d8e2f0"
            font-size="13">{model_label}</text>
      <text x="{chart_right - 115}" y="{chart_top + 16}" fill="#7ee787"
            font-size="12">Median</text>
      <text x="{chart_right - 115}" y="{chart_top + 33}" fill="#77b7ff"
            font-size="12">50% / 90% bands</text>
    </svg>
    """


def generate_html_report(
    *,
    title: str,
    series: pd.Series,
    scenario_results: dict[str, ScenarioPaths],
    backtest_summary: dict[str, dict[str, float | int]],
    output: str | Path,
) -> Path:
    """Write a durable model-comparison report to one self-contained HTML file."""

    if series.empty or not scenario_results:
        raise ValueError("series and scenario_results must not be empty")
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    observations = len(series)
    historical_return = float(series.iloc[-1] / series.iloc[0] - 1.0)
    years = max((series.index[-1] - series.index[0]).days / 365.25, 1e-9)
    cagr = (1.0 + historical_return) ** (1.0 / years) - 1.0

    endpoint_rows = []
    for model_name, result in scenario_results.items():
        summary = endpoint_summary(result)
        endpoint_rows.append(
            "<tr>"
            f"<td>{escape(model_name.replace('_', ' ').title())}</td>"
            f"<td>{summary['q50']:.1%}</td>"
            f"<td>{summary['q05']:.1%}</td>"
            f"<td>{summary['q95']:.1%}</td>"
            f"<td>{summary['probability_of_loss']:.1%}</td>"
            f"<td>{summary['expected_shortfall_95']:.1%}</td>"
            "</tr>"
        )

    backtest_rows = []
    for model_name, metrics in backtest_summary.items():
        backtest_rows.append(
            "<tr>"
            f"<td>{escape(model_name.replace('_', ' ').title())}</td>"
            f"<td>{int(metrics['windows'])}</td>"
            f"<td>{float(metrics['coverage_80']):.1%}</td>"
            f"<td>{float(metrics['coverage_95']):.1%}</td>"
            f"<td>{float(metrics['median_mae']):.1%}</td>"
            f"<td>{float(metrics['average_width_80']):.1%}</td>"
            "</tr>"
        )

    chart_model = (
        scenario_results["stationary_bootstrap"]
        if "stationary_bootstrap" in scenario_results
        else next(iter(scenario_results.values()))
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    :root {{ color-scheme: dark; --bg:#07111f; --card:#101d2e; --line:#283a51;
             --text:#e8eef7; --muted:#9cadc2; --accent:#7ee787; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font:15px/1.55 ui-sans-serif,system-ui,sans-serif;
            background:linear-gradient(145deg,#07111f,#0c1a2c); color:var(--text); }}
    main {{ width:min(1120px,92vw); margin:0 auto; padding:54px 0 80px; }}
    h1 {{ font-size:clamp(2rem,5vw,4.5rem); line-height:1.02; max-width:900px;
          margin:0 0 16px; letter-spacing:-.04em; }}
    h2 {{ margin-top:42px; font-size:1.45rem; }}
    p {{ color:var(--muted); max-width:820px; }}
    .eyebrow {{ color:var(--accent); text-transform:uppercase; letter-spacing:.16em;
                font-weight:700; font-size:.78rem; }}
    .metrics {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
                gap:14px; margin:28px 0; }}
    .metric,.panel {{ border:1px solid var(--line); background:rgba(16,29,46,.86);
                      border-radius:16px; padding:20px; }}
    .metric strong {{ display:block; font-size:1.8rem; margin-top:4px; }}
    .metric span {{ color:var(--muted); }}
    .panel {{ overflow:auto; }}
    table {{ width:100%; border-collapse:collapse; min-width:720px; }}
    th,td {{ text-align:right; padding:12px 10px; border-bottom:1px solid var(--line); }}
    th:first-child,td:first-child {{ text-align:left; }}
    th {{ color:var(--muted); font-size:.8rem; text-transform:uppercase; letter-spacing:.08em; }}
    svg {{ width:100%; height:auto; display:block; }}
    .note {{ border-left:3px solid #d29922; padding-left:14px; }}
    code {{ color:#a5d6ff; }}
  </style>
</head>
<body>
<main>
  <div class="eyebrow">Market Scenario Lab · probabilistic research</div>
  <h1>{escape(title)}</h1>
  <p>This report compares transparent forecasting baselines. It estimates ranges
     and calibration; it does not claim to know the future price.</p>
  <section class="metrics">
    <div class="metric"><span>Observations</span><strong>{observations:,}</strong></div>
    <div class="metric"><span>Historical span</span><strong>{years:.1f}y</strong></div>
    <div class="metric"><span>Historical CAGR</span><strong>{cagr:.1%}</strong></div>
    <div class="metric"><span>Models compared</span><strong>{len(scenario_results)}</strong></div>
  </section>

  <h2>Scenario fan</h2>
  <div class="panel">{fan_chart_svg(chart_model)}</div>

  <h2>Endpoint distribution</h2>
  <div class="panel">
    <table>
      <thead><tr><th>Model</th><th>Median</th><th>P5</th><th>P95</th>
      <th>Probability of loss</th><th>95% expected shortfall</th></tr></thead>
      <tbody>{''.join(endpoint_rows)}</tbody>
    </table>
  </div>

  <h2>Walk-forward calibration</h2>
  <div class="panel">
    <table>
      <thead><tr><th>Model</th><th>Windows</th><th>80% coverage</th>
      <th>95% coverage</th><th>Median MAE</th><th>Average 80% width</th></tr></thead>
      <tbody>{''.join(backtest_rows)}</tbody>
    </table>
  </div>

  <h2>Interpretation boundary</h2>
  <p class="note">Good calibration means an 80% interval contains approximately
     80% of out-of-sample outcomes. It does not mean the median path is a price
     target. Historical regimes, index composition and policy frameworks can change.</p>
</main>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
