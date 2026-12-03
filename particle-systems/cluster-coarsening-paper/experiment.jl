using AggDiff
using Parameters
using Distances
using Plots
using JLD2
import SciMLBase: strip_solution

p = Params(method=:SG, tmax=0.05, N=2^8, κ=1, dt0=5e-5,
           tsteps=1100, adapt_time=false, ftol_stationary=1e-10)
@unpack N = p

a = 0.05
b = 0.95
ρ0 = zeros(N)
ρ0[round(Int, N * a):round(Int, N * b)] .= 1.0

ℓ::Float64 = 0.08
γ::Float64 = 2000
W(x) = W_HK(x, γ, ℓ)
∇W(x) = ∇W_HK(x, γ, ℓ)

path = joinpath(Base.@__DIR__, "..", "runs", "cluster-coarsening-paper")
prob = Problem(p, ρ0, W; normalizeW=false)

# PDE (mean-field limit): clusters form, but no coarsening
sol_pde = compute_solution(prob, path=path)
generate_plots(save=true, path=path, ext="png")

# particle simulation
J = 120
u₀ = collect(range(a, b, J))
tmax = 0.05
sol = simulate_particles(∇W, J, noise=true, tmax=tmax, u₀=u₀; dt=0.00005)
save(joinpath(path, "particles_coalescence.jld2"), "sol", strip_solution(sol))
@load joinpath(path, "particles_coalescence.jld2") sol
plot_particles(sol, W; plot_energy=true, plot_lines=false)
plot!(dpi=1000)
savefig(joinpath(path, "particles_coalescence.png"))