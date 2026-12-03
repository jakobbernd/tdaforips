export simulate_clusters_masses, compare_pde_mass_dynamics_with_ode, cluster_intervals_from_positions
import DifferentialEquations: DiscreteCallback, ODEProblem, terminate!, solve, Rosenbrock23, AutoTsit5, Rodas4P, CallbackSet
import NonlinearSolve: NonlinearProblem, solve, TrustRegion, NewtonRaphson, SpeedMappingJL, RobustMultiNewton, QuasiNewtonAlgorithm, FastShortcutNonlinearPolyalg, AutoFiniteDiff, NonlinearFunction, NonlinearLeastSquaresProblem
import NaNMath
import Plots: plot, plot!, ylims, palette

"""
    ddirected(xl, xr)

Computes the directed distance from `xl` to `xr` on the unit circle [0, 1).
"""
function ddirected(xl, xr)
    if xl <= xr
        return xr - xl
    else
        return xr + 1 - xl
    end
end

function simulate_clusters_masses(
    masses0::Vector{Float64}, pos::Vector{Float64}, γ, ℓ;
    tmax=Inf, eps::Float64=1e-6,
    Δ::Float64=0.5, wprimeprime::Float64=1.0, sw::Float64=1.0,
    stop_when_stat=true, solverargs...)

    println("Simulating cluster masses with parameters: γ=$γ, ℓ=$ℓ, Δ=$Δ, w''(0)=$wprimeprime, sw=$sw")
    tspan = (0.0, tmax)
    β::Float64 = γ * ℓ * Δ
    sq = sqrt(γ * wprimeprime * exp(1.0)) / sqrt(2 * π * ℓ)

    function ϕl(m, β, sq, ℓ, sw, xl, xmid, xr)
        return 1.0 / (ddirected(xl, xmid) - 2 * sw * ℓ) * sq * m * NaNMath.sqrt(m) * exp(-β * m)
    end
    function ϕr(m, β, sq, ℓ, sw, xl, xmid, xr)
        return 1.0 / (ddirected(xmid, xr) - 2 * sw * ℓ) * sq * m * NaNMath.sqrt(m) * exp(-β * m)
    end
    function ϕ(m, β, sq, ℓ, sw, xl, xmid, xr)
        return ϕr(m, β, sq, ℓ, sw, xl, xmid, xr) + ϕl(m, β, sq, ℓ, sw, xl, xmid, xr)
    end
    function f!(du, u, p, t)
        K, pos, β, sq, ℓ, sw, remaining_cluster_indices = p
        # K: number of clusters
        du[1:K] .= 0.0
        for i in remaining_cluster_indices
            du[i] += ϕr(u[neighb_ind(i, -1, p)], β, sq, ℓ, sw, pos[neighb_ind(i, -2, p)], pos[neighb_ind(i, -1, p)], pos[neighb_ind(i, 0, p)])
            du[i] += ϕl(u[neighb_ind(i, 1, p)], β, sq, ℓ, sw, pos[neighb_ind(i, 0, p)], pos[neighb_ind(i, 1, p)], pos[neighb_ind(i, 2, p)])
            du[i] -= ϕ(u[i], β, sq, ℓ, sw, pos[neighb_ind(i, -1, p)], pos[neighb_ind(i, 0, p)], pos[neighb_ind(i, 1, p)])
        end
        nothing
    end

    # for a given cluster index i, finds the neighbouring
    # index which is n steps (to the left or right if n<0) away,
    # considering only the remaining clusters
    function neighb_ind(i, n, p)
        remaining_cluster_indices = p[end]
        idx = findfirst(x -> x == i, remaining_cluster_indices)
        return remaining_cluster_indices[mod1(idx + n, length(remaining_cluster_indices))]
    end

    # We use two callbacks: 
    # 1: One for ending the simulation when all clusters expect one have disappeared
    # 2. The other one for adapting the set of active clusters when one disappears, this is needed to not exchange mass via disappeared clusters

    function check_if_close_to_zero_or_one(u, t, integrator)
        return all(x -> abs(x) < eps || abs(x - 1) < eps, u)
    end
    endcb = DiscreteCallback(check_if_close_to_zero_or_one, terminate!)

    function adapt_active_cluster_set!(integrator)
        # println("Before:", integrator.p[1], integrator.p[end], " with masses ", integrator.u)
        idx = integrator.p[end][findfirst(i -> abs(integrator.u[i]) < eps, integrator.p[end])]
        # println("Deactivating cluster $idx at time ", integrator.t)
        newp = collect(integrator.p)
        deleteat!(newp[end], findfirst(x -> x == idx, newp[end])) # adapt remaining_cluster_indices
        newp[1] = integrator.p[1] - 1 # adapt number of clusters
        integrator.p = Tuple(newp)
        # println("After:", integrator.p[1], integrator.p[end])
        nothing
    end

    function check_if_disappeared(u, t, integrator)
        return integrator.p[1] > 1 && any(x -> abs(x) < eps, u)
    end
    adapt_active_cb = DiscreteCallback(check_if_disappeared, adapt_active_cluster_set!)

    cb = CallbackSet(adapt_active_cb, endcb)

    remaining_cluster_indices = collect(1:length(masses0))
    p = (length(masses0), pos, β, sq, ℓ, sw, remaining_cluster_indices)

    if stop_when_stat
        prob = ODEProblem(f!, masses0, tspan, p, callback=cb)
    else
        prob = ODEProblem(f!, masses0, tspan, p, callback=adapt_active_cb)
    end

    sol = solve(prob, Rosenbrock23(), solverargs...)
    return sol
end

"""
    cluster_intervals_from_positions(positions)

Computes the cluster intervals from the given cluster positions on the unit circle [0, 1) by just taking midpoints.
"""
function cluster_intervals_from_positions(positions)
    positions = sort(positions)
    intervals = [[0.0, (positions[1] + positions[2]) / 2]]
    for (i, pos) in collect(enumerate(positions))[2:end-1]
        push!(intervals, [(positions[i-1] + pos) / 2, (pos + positions[i+1]) / 2])
    end
    push!(intervals, [(positions[end-1] + positions[end]) / 2, 1.0])
    return intervals
end

function compare_pde_mass_dynamics_with_ode(dir, masses0::Vector{Float64}, positions0::Vector{Float64}, γ::Float64, ℓ::Float64; p::Params, kwargs...)
    plot_masses_of_clusters(dir, 0.01; intervals=cluster_intervals_from_positions(positions0), tmax=p.tmax)
    sol_masses_sim = simulate_clusters_masses(masses0, positions0, γ, ℓ;
        tmax=p.tmax, stop_when_stat=false,
        kwargs...)
    for i in 1:length(masses0)
        plot!(sol_masses_sim.t, sol_masses_sim[i, :], label="ODE simulation of cluster masses", xlabel="time", ylabel="mass", size=(800, 300), ylims=(0, 1), yticks=0:0.25:1, linestyle=:dash, color=palette(:tab10)[i])
    end
    return plot!(margin=5Plots.mm)
end
