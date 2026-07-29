# Methodology

## Objective

Market Scenario Lab estimates probability distributions for future wealth. It
does not produce a deterministic price target. Every model is evaluated against
future observations that were unavailable at its calibration date.

## Data transformation

Index levels must be positive total-return or wealth-index observations. Models
operate on log returns:

\[
r_t = \log(P_t/P_{t-1})
\]

CDI and IPCA percentage observations are converted into cumulative indices:

\[
I_t = 100 \prod_{i=1}^{t}(1 + x_i/100)
\]

The repository does not silently fill missing observations. Calendar alignment
must be explicit because IPCA is monthly while CDI and market indices are
typically daily.

## Models

### Log-linear baseline

A linear trend is fitted to log index levels. Future innovations use the sample
volatility of changes in trend residuals. This model is deliberately simple and
exists to measure whether additional complexity improves calibration.

### Geometric Brownian Motion

Daily log returns are modeled as independent Gaussian observations with
historical mean and volatility. GBM is transparent but does not preserve
volatility clustering or fat tails.

### Stationary block bootstrap

Historical log returns are sampled in blocks whose lengths follow a geometric
distribution. The expected block length defaults to 21 trading days. This
preserves portions of serial dependence and historical volatility episodes.

### Two-state regime switching

Historical observations are classified as low- or high-volatility using the
median rolling realized volatility. A smoothed two-state transition matrix and
state-specific return distributions are estimated. Simulations evolve the state
through that Markov transition matrix.

## Walk-forward validation

For each origin:

1. fit using observations at or before the origin;
2. simulate the configured future horizon;
3. save predictive quantiles;
4. compare them with the realized future return;
5. move to the next origin and repeat.

Primary metrics are 80% and 95% interval coverage, median absolute error and
average interval width. A useful model needs both calibration and informative
intervals; extremely wide intervals can achieve coverage without being useful.

## Reproducibility

Every simulation receives an explicit seed. The Python and Julia engines expose
their random seeds and avoid hidden market-data calls during modeling.
