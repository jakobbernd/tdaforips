using AggDiff
using Parameters
using Distances
using Plots
using LsqFit
using Statistics
using LinearAlgebra

p = Params(method=:SG, tmax=0.0005, N=2^7, κ=1, dt0=2^(-20), ftol_stationary=1e-10)
@unpack N = p

ℓ = 0.5
γ = 100.0
W(x) = W_HK(x, γ, ℓ)

path = Base.@__DIR__
prob = Problem(p, ones(N), W)

# Calculate stationary solution
res = calculate_stat_sol(prob)

x = range(0, 1, N)
y = res.ρstat / N

# Plot stationary state
scatter(x, y, label="stationary state", xlabel="space", ylabel="density", legend=:topright)

# Gaussian fit: a * exp(-0.5 * ((x - μ)/σ)^2)
gauss(x, p) = p[1] * exp.(-0.5 * ((x .- p[2]) ./ p[3]) .^ 2)
p0 = [maximum(y), x[argmax(y)], 0.05]  # Initial guesses

fit = curve_fit(gauss, x, y, p0)
fitted_params = fit.param
σ_fitted = fitted_params[3]

plot!(x, gauss(x, fitted_params), label="fitted Gaussian", lw=2, yscale=:log10, yticks=[10.0^(i) for i in range(floor(Int, log10(minimum(y))),floor(Int, log10(maximum(y))))], legend=:topright)
savefig(joinpath(path, "single-cluster-state.pdf"))

println("Variance of fitted Gaussian: ", σ_fitted^2)
println("Residual norm: ", norm(y .- gauss(x, fitted_params)))

println("expected variance:", ℓ / (γ))
println("variance of fitted gaussian: ", σ_fitted^2)