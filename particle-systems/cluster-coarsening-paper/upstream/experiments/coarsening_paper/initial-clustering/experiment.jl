using AggDiff
using Parameters
using Distances
using Plots

p = Params(method=:SG, tmax=0.0005, N=2^8, κ=1, dt0=2^(-20), ftol_stationary=1e-10)
@unpack N = p

a = 0.01
b = 0.99
ρ0 = zeros(N)
ρ0[floor(Int, a * N):floor(Int, b * N)] .= 1.0

ℓ::Float64 = 0.1
γ::Float64 = 10000
W(x) = W_HK(x, γ, ℓ)
∇W(x) = ∇W_HK(x, γ, ℓ)

path = Base.@__DIR__
prob = Problem(p, ρ0, W)

# PDE simulation
sol = compute_solution(prob, path=path)
generate_plots(save=true, path=path, ext="png")

# ρ_stat, .. = calculate_stat_sol(prob)
# scatter(range(0,1,N), ρ_stat)


# particle simulations
J = 300
u₀ = collect(range(0, 1, J))
sol = simulate_particles(∇W, J, noise=true, tmax=0.001, u₀=u₀)
plot_particles(sol, W; plot_energy=false, plot_lines=false)
plot!(dpi=1000)
savefig(joinpath(path, "particles.png"))


