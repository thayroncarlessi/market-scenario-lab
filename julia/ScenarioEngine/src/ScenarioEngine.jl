module ScenarioEngine

using Random
using Statistics

export RiskSummary
export gbm_terminal_returns
export regime_terminal_returns
export stationary_bootstrap_terminal_returns
export summarize_risk

"""Loss-positive endpoint risk statistics."""
struct RiskSummary
    median_return::Float64
    probability_of_loss::Float64
    value_at_risk::Float64
    expected_shortfall::Float64
    scenarios::Int
    confidence_level::Float64
end

function validate_simulation(horizon::Integer, scenarios::Integer)
    horizon > 0 || throw(ArgumentError("horizon must be positive"))
    scenarios >= 2 || throw(ArgumentError("scenarios must be at least 2"))
end

"""
    gbm_terminal_returns(mean_log_return, volatility; horizon, scenarios, seed=42)

Simulate terminal simple returns under a geometric Brownian Motion calibration.
"""
function gbm_terminal_returns(
    mean_log_return::Real,
    volatility::Real;
    horizon::Integer,
    scenarios::Integer,
    seed::Integer = 42,
)::Vector{Float64}
    validate_simulation(horizon, scenarios)
    mean_value = Float64(mean_log_return)
    volatility_value = Float64(volatility)
    isfinite(mean_value) || throw(ArgumentError("mean_log_return must be finite"))
    isfinite(volatility_value) && volatility_value >= 0 ||
        throw(ArgumentError("volatility must be finite and non-negative"))

    rng = MersenneTwister(seed)
    terminal_log_returns = (
        horizon * mean_value .+
        sqrt(horizon) * volatility_value .* randn(rng, scenarios)
    )
    return exp.(terminal_log_returns) .- 1.0
end

"""
    stationary_bootstrap_terminal_returns(log_returns; horizon, scenarios,
                                           expected_block_length=21, seed=42)

Stationary bootstrap with geometrically distributed block lengths.
"""
function stationary_bootstrap_terminal_returns(
    log_returns::AbstractVector{<:Real};
    horizon::Integer,
    scenarios::Integer,
    expected_block_length::Integer = 21,
    seed::Integer = 42,
)::Vector{Float64}
    validate_simulation(horizon, scenarios)
    expected_block_length >= 2 ||
        throw(ArgumentError("expected_block_length must be at least 2"))
    returns = Float64.(log_returns)
    length(returns) >= 60 || throw(ArgumentError("at least 60 returns are required"))
    all(isfinite, returns) || throw(ArgumentError("log_returns must be finite"))

    rng = MersenneTwister(seed)
    restart_probability = 1.0 / expected_block_length
    sample_size = length(returns)
    terminal = Vector{Float64}(undef, scenarios)
    for scenario in eachindex(terminal)
        index = rand(rng, 1:sample_size)
        cumulative_return = 0.0
        for _ in 1:horizon
            cumulative_return += returns[index]
            if rand(rng) < restart_probability
                index = rand(rng, 1:sample_size)
            else
                index = mod1(index + 1, sample_size)
            end
        end
        terminal[scenario] = exp(cumulative_return) - 1.0
    end
    return terminal
end

"""
    regime_terminal_returns(transition, means, volatilities; current_state,
                            horizon, scenarios, seed=42)

Simulate terminal returns from a two-state Markov return model.
"""
function regime_terminal_returns(
    transition::AbstractMatrix{<:Real},
    means::AbstractVector{<:Real},
    volatilities::AbstractVector{<:Real};
    current_state::Integer,
    horizon::Integer,
    scenarios::Integer,
    seed::Integer = 42,
)::Vector{Float64}
    validate_simulation(horizon, scenarios)
    size(transition) == (2, 2) ||
        throw(ArgumentError("transition must be a 2×2 matrix"))
    length(means) == 2 || throw(ArgumentError("means must contain two values"))
    length(volatilities) == 2 ||
        throw(ArgumentError("volatilities must contain two values"))
    current_state in (1, 2) || throw(ArgumentError("current_state must be 1 or 2"))

    transition_values = Float64.(transition)
    mean_values = Float64.(means)
    volatility_values = Float64.(volatilities)
    all(isfinite, transition_values) ||
        throw(ArgumentError("transition probabilities must be finite"))
    all(>=(0.0), transition_values) ||
        throw(ArgumentError("transition probabilities must be non-negative"))
    all(isapprox.(sum(transition_values, dims = 2), 1.0; atol = 1e-10)) ||
        throw(ArgumentError("transition rows must sum to one"))
    all(isfinite, mean_values) || throw(ArgumentError("means must be finite"))
    all(isfinite, volatility_values) && all(>=(0.0), volatility_values) ||
        throw(ArgumentError("volatilities must be finite and non-negative"))

    rng = MersenneTwister(seed)
    terminal = Vector{Float64}(undef, scenarios)
    for scenario in eachindex(terminal)
        state = Int(current_state)
        cumulative_return = 0.0
        for _ in 1:horizon
            state = rand(rng) <= transition_values[state, 1] ? 1 : 2
            cumulative_return += mean_values[state] + volatility_values[state] * randn(rng)
        end
        terminal[scenario] = exp(cumulative_return) - 1.0
    end
    return terminal
end

"""Calculate median, loss probability, VaR and Expected Shortfall."""
function summarize_risk(
    terminal_returns::AbstractVector{<:Real};
    confidence_level::Real = 0.95,
)::RiskSummary
    values = Float64.(terminal_returns)
    length(values) >= 2 || throw(ArgumentError("at least two scenarios are required"))
    all(isfinite, values) || throw(ArgumentError("terminal_returns must be finite"))
    confidence = Float64(confidence_level)
    0.5 < confidence < 1.0 ||
        throw(ArgumentError("confidence_level must be between 0.5 and 1"))

    losses = .-values
    value_at_risk = quantile(losses, confidence)
    tail = filter(loss -> loss >= value_at_risk, losses)
    return RiskSummary(
        median(values),
        mean(values .< 0.0),
        value_at_risk,
        mean(tail),
        length(values),
        confidence,
    )
end

end
