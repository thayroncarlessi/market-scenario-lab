# market-scenario-lab

[![Python CI](https://github.com/thayroncarlessi/market-scenario-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/thayroncarlessi/market-scenario-lab/actions/workflows/ci.yml)
[![Julia CI](https://github.com/thayroncarlessi/market-scenario-lab/actions/workflows/julia-ci.yml/badge.svg)](https://github.com/thayroncarlessi/market-scenario-lab/actions/workflows/julia-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f.svg)](LICENSE)

Probabilistic forecasting and honest walk-forward validation for Brazilian
equity and fixed-income markets.

The project asks:

> Which future wealth ranges are plausible, how often are the probability bands
> calibrated, and how sensitive are conclusions to the selected model?

It does **not** turn a 20-year trend line into a price target.

## MVP

Four transparent models share one simulation interface:

1. log-linear trend baseline;
2. Geometric Brownian Motion;
3. stationary block bootstrap;
4. two-state volatility-regime simulation.

They are compared out of sample using rolling forecast origins. The intended
official Brazilian study combines:

- Ibovespa total-return index;
- IMA-B 5;
- CDI (BCB SGS series 12);
- IPCA (BCB SGS series 433).

Python handles data, model estimation, walk-forward evaluation and reporting.
Julia provides a native high-throughput terminal-scenario engine.

## Quick start

```bash
python -m pip install -e ".[dev]"
pytest -q
ruff check .

# Fully offline 20-year synthetic study
scenario-lab demo --scenarios 5000 --horizon-years 5
```

Open `artifacts/demo-report.html`. The demo is explicitly synthetic: it tests
the workflow without presenting generated observations as historical evidence.

## Official BCB data

```bash
scenario-lab fetch-bcb \
  --start 2006-01-01 \
  --output data/processed/bcb_macro.csv
```

Long histories are requested in bounded chunks. Percentage observations are
preserved and cumulative CDI/IPCA indices are added. See the official
[BCB SGS webservices](https://www.bcb.gov.br/gestao_site/webservices.asp?frame=1).

## Analyze an official index file

```bash
scenario-lab analyze-csv \
  --input data/raw/official_index.csv \
  --date-column Data \
  --value-column Indice \
  --title "IMA-B 5: twenty-year scenario study"
```

The CSV adapter validates dates, positive levels and uniqueness. It never
silently fills missing observations.

Official reference pages:

- [Ibovespa at B3](https://www.b3.com.br/pt_br/market-data-e-indices/indices/indices-amplos/ibovespa.htm)
- [IMA indices at ANBIMA](https://www.anbima.com.br/informacoes/ima/ima.asp)

## Julia engine

```bash
julia --project=julia/ScenarioEngine \
  -e 'using Pkg; Pkg.instantiate(); Pkg.test()'

julia --project=julia/ScenarioEngine \
  julia/ScenarioEngine/benchmarks/terminal_scenarios.jl
```

The Julia package implements GBM, stationary block bootstrap, two-state regime
simulation, VaR and Expected Shortfall without third-party dependencies.

## Validation contract

At every walk-forward origin, models use only information available on or
before that date. The report evaluates:

- 80% and 95% interval coverage;
- median forecast absolute error;
- interval width;
- probability of loss;
- Value at Risk and Expected Shortfall.

A nominal 80% interval should contain approximately 80% of realized
out-of-sample outcomes. Wide intervals are penalized through a separate width
metric.

Read [Methodology](docs/METHODOLOGY.md), [Data sources](docs/DATA_SOURCES.md)
and [Model risk](docs/MODEL_RISK.md).

## Relationship to fixed-income-quant

[fixed-income-quant](https://github.com/thayroncarlessi/fixed-income-quant)
contains instrument-level performance, bond quoting and fixed-income Monte
Carlo primitives. This repository focuses on historical scenario research,
model comparison and forecast calibration.

MIT licensed. Research software; not investment, accounting or legal advice.
