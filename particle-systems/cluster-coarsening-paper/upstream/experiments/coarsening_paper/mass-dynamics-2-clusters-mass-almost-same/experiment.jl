using AggDiff
using Parameters
using Distances
using Plots
using Blink

p = Params(method=:SG, tmax=30.0, N=2^8, κ=1, dt0=2^(-10), ftol_stationary=1e-10, adapt_time=true, ftol_evolution=1e-10
)
@unpack N = p

masses0 = [0.45, 0.55]
positions0 = [0.25, 0.75]
ℓ::Float64 = 0.05
γ::Float64 = 1000

ρ0 = multi_clustered_state(masses0, positions0, γ, ℓ, p)
W(x) = W_HK(x, γ, ℓ)
∇W(x) = ∇W_HK(x, γ, ℓ)

path = Base.@__DIR__
prob = Problem(p, ρ0, W)

sol = compute_solution(prob, path=path)
generate_plots(save=true, path=path)

compare_pde_mass_dynamics_with_ode(path, masses0, positions0, γ, ℓ; p=p)
plot!(dpi=1000)
savefig(joinpath(path, "clusters-masses-comparison.png"))

# test_correction(path, masses0, positions0, γ, ℓ, p)


using JLD2
using LaTeXStrings
@load joinpath(path, "SG.jld2") T ρdata tsteps x
p1 = plot_masses_of_clusters(path, 0.01; intervals=cluster_intervals_from_positions(positions0), tmax=p.tmax)
p2 = heatmap(T, x, ρdata[:, 1:tsteps], c=cgrad(:thermal, scale=:exp), ylabel="space", xlabel="time", link=:all, colorbar=false)
plot(p1, p2, layout=(2,1), link=:all, dpi=1000)
savefig(joinpath(path, "2-clusters-masses-with-heatmap.png"))

