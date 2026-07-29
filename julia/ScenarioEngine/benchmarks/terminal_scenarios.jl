using ScenarioEngine

scenarios = 1_000_000

# Warm up compilation before measuring.
gbm_terminal_returns(0.0003, 0.01; horizon = 1_260, scenarios = 1_000, seed = 1)

elapsed = @elapsed terminal = gbm_terminal_returns(
    0.0003,
    0.01;
    horizon = 1_260,
    scenarios = scenarios,
    seed = 2026,
)
report = summarize_risk(terminal, confidence_level = 0.95)

println("Scenarios: ", scenarios)
println("Horizon: 1,260 trading days")
println("Elapsed seconds: ", round(elapsed, digits = 4))
println("Scenarios per second: ", round(Int, scenarios / elapsed))
println("Median terminal return: ", round(report.median_return, digits = 4))
println("Probability of loss: ", round(report.probability_of_loss, digits = 4))
println("95% Expected Shortfall: ", round(report.expected_shortfall, digits = 4))
