using AggDiff
using Parameters
using Distances
using Plots
using LaTeXStrings

p = Params(method=:SG, tmax=25, N=2^8, κ=1, dt0=2^(-10), ftol_stationary=1e-9)
@unpack N = p

masses0 = [0.1, 0.3, 0.6]
positions0 = [1 / 6, 3 / 6, 5 / 6]
ℓ::Float64 = 0.05
γ::Float64 = 500

ρ0 = multi_clustered_state(masses0, positions0, γ, ℓ, p)
α, β, a = 1.0, 3.0, 0.5
W(x) = W_piecewiseparabola(x, γ, ℓ, α, β, a)
∇W(x) = ∇W_piecewiseparabola(x, γ, ℓ, α, β, a)

# W(x) = W_HK(x, γ, ℓ)
# ∇W(x) = ∇W_HK(x, γ, ℓ)
path = Base.@__DIR__
prob = Problem(p, ρ0, W)


sol = compute_solution(prob, path=path)
generate_plots(save=true, path=path; tmax=p.tmax)

compare_pde_mass_dynamics_with_ode(path,
    masses0, positions0, γ, ℓ; p=p, stop_when_stat=false, tmax=p.tmax,
    Δ=Δ_piecewiseparabola(α, β, a), wprimeprime=wprimeprime_piecewiseparabola(α, β, a))
# plot!(;xlim=(0,10))
plot!(legend=false, framestyle=:box, dpi=1000)
savefig(joinpath(path, "clusters-masses-comparison.png"))

sol_masses_sim = simulate_clusters_masses(masses0, positions0, γ, ℓ; tmax=100.0,
    Δ=Δ_piecewiseparabola(α, β, a),
    wprimeprime=wprimeprime_piecewiseparabola(α, β, a), eps=1e-5
)
plot(sol_masses_sim, xlabel="time", ylabel="masses", lw=2, legend=false)


xx = collect(range(-1.3, 1.3, length=600))
plot([(x, w_piecewiseparabola(x, α, β, a)) for x in xx],
    #label=latexstring("piecewise parabolic potential \$w(x)\$"), 
    xlabel="space", ylabel=L"w(x)", legend=false, dpi=1000, size=(376, 300))
savefig(joinpath(path, "potential.png"))

