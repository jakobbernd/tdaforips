using AggDiff
using Parameters
using Distances
using Plots

p = Params(method=:SG, tmax=10.0, N=2^8, κ=1, dt0=2^(-10), ftol_stationary=1e-10)
@unpack N = p

masses0 = [0.2, 0.3, 0.5]
# positions0 = [0.1, 0.3, 0.7]
positions0 = [1 / 6, 3 / 6, 5 / 6]
ℓ::Float64 = 0.05
γ::Float64 = 1000

ρ0 = multi_clustered_state(masses0, positions0, γ, ℓ, p)
W(x) = W_HK(x, γ, ℓ)
∇W(x) = ∇W_HK(x, γ, ℓ)

path = Base.@__DIR__
prob = Problem(p, ρ0, W)#=  =#

sol = compute_solution(prob, path=path)
generate_plots(save=true, path=path; tmax=8.0)

compare_pde_mass_dynamics_with_ode(path, masses0, positions0, γ, ℓ; p=p, stop_when_stat=false, tmax=8.0)
# plot!(;xlim=(0,10))
plot!(legend=false, framestyle=:box, dpi=1000)
savefig(joinpath(path, "clusters-masses-comparison.png"))


