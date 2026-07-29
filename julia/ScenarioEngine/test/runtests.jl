using Random
using ScenarioEngine
using Statistics
using Test

@testset "GBM terminal simulation" begin
    first = gbm_terminal_returns(
        0.0003,
        0.01;
        horizon = 252,
        scenarios = 100_000,
        seed = 2026,
    )
    second = gbm_terminal_returns(
        0.0003,
        0.01;
        horizon = 252,
        scenarios = 100_000,
        seed = 2026,
    )
    @test first == second
    @test length(first) == 100_000
    @test mean(log1p.(first)) ≈ 252 * 0.0003 atol = 0.002
    @test std(log1p.(first)) ≈ sqrt(252) * 0.01 rtol = 0.02
end

@testset "Stationary bootstrap" begin
    rng = MersenneTwister(7)
    returns = 0.0002 .+ 0.01 .* randn(rng, 2_000)
    simulated = stationary_bootstrap_terminal_returns(
        returns;
        horizon = 252,
        scenarios = 5_000,
        expected_block_length = 21,
        seed = 8,
    )
    @test length(simulated) == 5_000
    @test all(>(-1.0), simulated)
    @test std(simulated) > 0
end

@testset "Regime switching and risk summary" begin
    transition = [0.98 0.02; 0.08 0.92]
    simulated = regime_terminal_returns(
        transition,
        [0.0003, -0.0002],
        [0.008, 0.022];
        current_state = 1,
        horizon = 252,
        scenarios = 10_000,
        seed = 9,
    )
    report = summarize_risk(simulated, confidence_level = 0.95)
    @test report.scenarios == 10_000
    @test 0 <= report.probability_of_loss <= 1
    @test report.expected_shortfall >= report.value_at_risk
end

@testset "Fail-closed validation" begin
    @test_throws ArgumentError gbm_terminal_returns(
        0.0,
        -0.1;
        horizon = 10,
        scenarios = 10,
    )
    @test_throws ArgumentError stationary_bootstrap_terminal_returns(
        [0.01, 0.02];
        horizon = 10,
        scenarios = 10,
    )
    @test_throws ArgumentError regime_terminal_returns(
        [0.8 0.3; 0.2 0.8],
        [0.0, 0.0],
        [0.1, 0.2];
        current_state = 1,
        horizon = 10,
        scenarios = 10,
    )
end
