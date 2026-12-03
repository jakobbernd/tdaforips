export calculate_stat_sol, kirkwood_monroe, conv, calc_free_energy, calc_dissipation, predicted_n_initial_clusters, mode_with_maximal_growth_rate, create_restarted_prob_from_file_at_time, StationarySolution, NotConvergedError, computeWW, vardensity, pgaussian, multi_clustered_state
import Parameters: @unpack
import NonlinearSolve: NonlinearProblem, solve, TrustRegion, NewtonRaphson, SpeedMappingJL, RobustMultiNewton, QuasiNewtonAlgorithm, FastShortcutNonlinearPolyalg
import SciMLBase: successful_retcode
import NLsolve: fixedpoint
import JLD2: @load
import QuadGK: quadgk
import Distances: peuclidean

# truncated log for use in upwind flux
logPos(s) = s > eps(1.0) ? log(s) : log(eps(1.0))
# Boltzmann entropy function continuously extended to 0
λBoltz(s) = s > zero(0) ? s * log(s) : zero(s)

# functions related to calculate the flux for Scharfetter-Gummel
ακ(a, b, v, p::Params) = (logPos(a) - logPos(b) + v / p.κ) * θκ(a, b, v, p)
CTκ(s, p::Params) = s == 0 ? 1 : s / (2 * p.κ) * coth(s / (2 * p.κ))

struct NotConvergedError <: Exception end

# flux function for Scharfetter-Gummel
function θκ(a, b, v, p::Params)
    @unpack κ = p
    # see (2.7)
    # original formula: return v == 0 ? κ * (a - b) : v * (a * exp(v / (2 * κ)) - b * exp(-v / (2 * κ))) / (exp(v / (2 * κ)) - exp(-v / (2 * κ)))
    # numerically more stable version  
    if exp(v / (2 * κ)) == 1.0
        # avoid division by zero
        return κ * (a - b)
    else
        # avoids exponential to yield infinity, but allows exponential to yield zero
        m = abs(v) / (2 * κ)
        return v * (a * exp(v / (2 * κ) - m) - b * exp(-v / (2 * κ) - m)) / (exp(v / (2 * κ) - m) - exp(-v / (2 * κ) - m))
    end
end

# convolution with interaction potential
function conv(ρ, N, dx, WW)
    return [dx * sum(ρ[j] * WW[abs(K - j)+1] for j = 1:N) for K = 1:N]
end

function conv(ρ, prob::Problem)
    return conv(ρ, prob.p.N, prob.p.dx, prob.WW)
end

function kirkwood_monroe(ρ, p::Params, WW)
    ρ1 = -1 / p.κ * conv(ρ, p.N, p.dx, WW)
    ρ1 = exp.(ρ1 .- maximum(ρ1) .+ 300) # substract maximum and add 300 since exp(300) is not infinity. It's okay for the exponential to evaluate to zero, we want avoid it to be infinity
    return ρ1 ./ (p.dx * sum(ρ1))
end

function kirkwood_monroe(ρ, prob::Problem)
    return kirkwood_monroe(ρ, prob.p, prob.WW)
end

function calc_free_energy(ρ, V, p::Params)
    @unpack dx, κ = p
    return dx * (κ * sum(λBoltz.(ρ)) + ρ' * V / 2)
end

function calc_dissipation(ρ, V, p::Params)
    @unpack dx, κ, N = p
    return 1 / dx .* κ * sum(ακ(ρ[k], ρ[mod1(k + 1, N)], V[k] - V[mod1(k + 1, N)], p) + ακ(ρ[k], ρ[mod1(k - 1, N)], V[k] - V[mod1(k - 1, N)], p) for k = 1:N)
end

struct StationarySolution
    ρstat::Vector{Float64}
    free_energy::Float64
    free_energy_uniform::Float64
    dissipation::Float64
end

# other solver choices: TrustRegion(), NewtonRaphson(), SpeedMappingJL(), FastShortcutNonlinearPolyalg()
function calculate_stat_sol(prob::Problem; ρstat0=nothing, solver=TrustRegion(), solver_kwargs...)
    # Calculates convolution of ρ with W
    @unpack N, N2, κ, dx, ftol_stationary = prob.p
    if ρstat0 === nothing
        ρstat0 = zeros(N)
        ρstat0[N2] = N
    end
    println("Calculating stationary solution...")
    ρstat0 = ρstat0 ./ (dx * sum(ρstat0))

    function f!(ρ, κ)
        ρ = kirkwood_monroe(ρ, prob) .- ρ
    end

    fix_prob = NonlinearProblem(f!, ρstat0, κ)

    sol = solve(fix_prob, solver, abstol=ftol_stationary, solver_kwargs...)
    println("Return code: ", sol.retcode)
    show(stdout, "text/plain", sol.stats)
    println("\n")

    ρstat = sol.u

    println("Oscillation of stationary state : ", maximum(ρstat) - minimum(ρstat))

    free_energy_uniform = calc_free_energy(ones(N), conv(ones(N), prob), prob.p)
    VStat = conv(ρstat, prob)
    free_energy_stat = calc_free_energy(ρstat, VStat, prob.p)

    if free_energy_stat > free_energy_uniform
        println("Free Energy of stationary solution > uniform solution")
    elseif free_energy_stat < free_energy_uniform
        println("Free Energy of stationary solution < uniform solution")
    end

    println("Free Energy uniform solution    : ", free_energy_uniform)

    println("Free Energy stationary solution : ", free_energy_stat)
    dissipation_stat = calc_dissipation(ρstat, VStat, prob.p)
    println("dissipation of stationary state : ", dissipation_stat)
    println("L∞-norm of Kirkwood-Monroe(ρstat) - ρstat : ", (maximum(abs.(kirkwood_monroe(ρstat, prob) - ρstat))))
    if !successful_retcode(sol)
        throw(NotConvergedError())
        ρstat = [NaN for i = 1:N]
    end

    return StationarySolution(ρstat, free_energy_stat, free_energy_uniform, dissipation_stat)
end

function mode_with_maximal_growth_rate(p::Params, W::Function; n_frequences=150)
    # frequency with maximum growth rate
    return argmax(k -> -1 / p.L * k^2 * quadgk(x -> W(x) * cos(k * x), 0, p.L)[1] - p.κ * k^2, range(start=0, step=2π / p.L, length=n_frequences))
end

# computes predicted number of initial clusters based on Papanicolau-Garnier-Yang paper
# Params:
#   prob: Problem
#   n_frequences: Int, number of frequences to consider when calculating maximum growth rate
function predicted_n_initial_clusters(p::Params, W; kwargs...)
    # frequency with maximum growth rate
    k_max = mode_with_maximal_growth_rate(p, W; kwargs...)
    # println("k_max: ", k_max)
    println("Inter-cluster distance: ", 2 * π / k_max)
    return p.L * k_max / (2 * π)
end

# computes the variance of a density
function vardensity(ρ, x)
    ρmean = sum(ρ .* x) / sum(ρ)
    return sum((x .- ρmean) .^ 2 .* ρ) / sum(ρ)
end


# returns values of periodic Gaussian distribution on 1 dim torus of length L
function pgaussian(x, μ, σ; L=1.0)
    return 1 / sqrt(2π * σ^2) * exp(-(peuclidean(x, μ, L))^2 / (2 * σ^2))
end

function cluster_variance(m, γ, ℓ)
    return ℓ / (γ * m)
end

function multi_clustered_state(masses, positions, γ, ℓ, p; var=cluster_variance)
    ρ0 = zeros(p.N)
    if length(positions) != length(masses)
        masses = [masses..., 1.0 - sum(masses)]
    end
    for (pos, m) in zip(positions, masses)
        ρ0 += [m .* pgaussian(x, pos, sqrt(var(m, γ, ℓ))) for x in p.x]
    end
    return ρ0
end