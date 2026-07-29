# Model risk

This project is research software, not investment advice.

- Twenty years of daily data contains thousands of observations but only a few
  independent five-year market outcomes.
- Historical index composition, monetary policy, taxation and market structure
  can change.
- Linear regression extrapolates a trend and is not a causal forecast.
- GBM understates volatility clustering, jumps and heavy tails.
- Block bootstrap can reproduce historical crises but cannot invent a crisis
  outside the observed sample.
- The two-state model compresses the market into a deliberately simple regime
  representation.
- Backtest coverage is itself estimated from a finite number of forecast
  windows.
- VaR and Expected Shortfall depend on model assumptions, horizon and sampling
  error.

Results should be presented as conditional scenarios. Production use requires
independent data controls, calibration review, stress scenarios, transaction
costs and governance.
