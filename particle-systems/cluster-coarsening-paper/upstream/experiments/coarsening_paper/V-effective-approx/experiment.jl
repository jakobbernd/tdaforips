using AggDiff
using Parameters
using Distances
using Plots
using Interact
using LsqFit
using LaTeXStrings

p = Params(method=:SG, tmax=10.0, N=2^7, κ=1, dt0=0.002, ftol_stationary=1e-10, adapt_time=true)
@unpack N = p

masses0 = [0.5, 0.4, 0.1]
positions0 = [0.15, 0.5, 0.8]
ℓ::Float64 = 0.05
γ::Float64 = 1000

ρ0 = multi_clustered_state(masses0, positions0, γ, ℓ, p)
W(x) = W_HK(x, γ, ℓ)
∇W(x) = ∇W_HK(x, γ, ℓ)

path = Base.@__DIR__
prob = Problem(p, ρ0, W; normalizeW=false)

function Veff_approx(x, masses, positions, γ, ℓ; wprimeprime=1.0, Δ=0.5)
    # Approximate effective potential by parabolas
    V = 0.0
    for (m, pos) in zip(masses, positions)
        if abs(x - pos) < 3 * ℓ
            V += min(0.0, -γ * ℓ * Δ * m + (γ * wprimeprime * m) / (2 * ℓ) * (x - pos)^2 + 0.5)
        end
    end
    return V
end

ρ = multi_clustered_state(masses0, positions0, γ, ℓ, p)
Veff = conv(ρ, prob)

plot(
    prob.p.x,
    Veff,
    color=:red,
    xlabel="x",
    label=L"V_{\rm eff}",
    size=(1000, 300)
)

plot!(prob.p.x, [Veff_approx(x, masses0, positions0, γ, ℓ; wprimeprime=1.0, Δ=0.5) for x in prob.p.x],
    color=:blue,
    label=L"Approximation of $V_{\rm eff}$",
    xlabel="x",
    style=:dashdot,
    linewidth=3.0
    # title="Effective Potential Approximation"
)
savefig(joinpath(path, "Veff-approximation.pdf"))
