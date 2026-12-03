# module BifurcationDiagram
using AggDiff
using Parameters
using Distances
using Plots
using LaTeXStrings
using JLD2
using QuadGK
path = Base.@__DIR__
# plotlyjs()
gr()

W(x, γ, ℓ) = W_HK(x, γ, ℓ)

struct MyStationaryState
    γ::Float64
    ℓ::Float64
    ρstat::Vector{Float64}
    free_energy::Float64
    free_energy_uniform::Float64
    dissipation::Float64
    prob::Problem
    predicted_n_initial_clusters::Int
end

function compute_bifurcation()
    p = Params(method=:SG, tmax=100.0, N=2^8, κ=1, dt0=2^(-6), ftol_stationary=1e-9)
    @unpack N, N2 = p
    γinterval = [0.0, 200.0]
    ℓ::Float64 = 0.1
    γstep = 1.0
    γstepmin = 0.01
    γ::Float64 = γinterval[2]
    data = Vector{Any}()
    ρstat0 = zeros(N)
    ρstat0[N2] = N
    while γ > γinterval[1]
        println("γ=$(γ), γstep=$(γstep)")
        W_(x) = W_HK(x, γ, ℓ)
        path = Base.@__DIR__
        prob = Problem(p, ρstat0, W_)
        sol_stat = nothing
        try
            sol_stat = calculate_stat_sol(prob; ρstat0=ρstat0)
        catch e
            if isa(e, NotConvergedError)
                println("NotConvergedError, γ=$(γ), γstep=$(γstep)")
                γstep /= 2
                γ += γstep
                if γstep < γstepmin
                    break
                end
            else
                rethrow(e)
            end
        else
            push!(data, MyStationaryState(γ, ℓ, sol_stat.ρstat, sol_stat.free_energy, sol_stat.free_energy_uniform, sol_stat.dissipation, prob, predicted_n_initial_clusters(p, W_)))
            γ -= γstep
            ρstat0 = sol_stat.ρstat
        end
    end
    γ_sharp = γ_sharp_linear_stability(Params(), x -> W(x, 1, ℓ); γ_basis=1)
    println("γ_sharp_linear_stability=", γ_sharp)
    return data, γ_sharp
end

# Plotting the bifurcation diagram
function plot_variant1(data)
    free_energy_data = [(state.γ, state.free_energy - state.free_energy_uniform) for state in data]
    p1 = plot(free_energy_data, xlabel=L"\gamma", ylabel=L"$\mathcal{F}(\rho) - \mathcal{F}(\rho_{\mathrm{unif}})$", label="Free Energy")
    lens!(p1, [110, 115], [-0.07, 0.07], inset=(1, bbox(0.5, 0.0, 0.4, 0.4)))

    L1_diff_data = [(state.γ, sum(abs.(state.ρstat - ones(length(state.ρstat))))) for state in data]
    p2 = plot(L1_diff_data, xlabel=L"\gamma", ylabel=L"$L^1(\rho - \rho_{\mathrm{unif}})$", label="L1 Difference")

    variance_data = [(state.γ, vardensity(state.ρstat, state.prob.p.x)) for state in data]
    p3 = plot(variance_data, xlabel=L"\gamma", ylabel=L"$\sigma^2(\rho)$", label="Variance")

    # Plotting the number of clusters
    n_clusters_data = [(state.γ, state.predicted_n_initial_clusters) for state in data]
    p4 = plot(n_clusters_data, xlabel=L"\gamma", ylabel=L"$n_{clusters}$", label="Predicted number of initial clusters")

    return plot(p1, p2, p3, p4, layout=(4, 1), size=(400, 1000))
end

function plot_variant2(data, γ_sharp)
    γinterval = [data[end].γ, data[1].γ]
    γ_energyequal = maximum(data[i].γ for i in eachindex(data) if data[i].free_energy >= data[i].free_energy_uniform)

    color1 = :blue
    color2 = :red
    free_energy_data = [(state.γ, state.free_energy - state.free_energy_uniform) for state in data]
    L1_diff_data = [(state.γ, sum(abs.(state.ρstat - ones(length(state.ρstat))))) for state in data]

    kw = (; xlims=(100.0, γinterval[2]))
    plot(free_energy_data, xaxis=L"interaction strength $\gamma$", yaxis=L"$\mathcal{F}(\rho_\gamma) - \mathcal{F}(\rho_{\mathrm{unif}})$", label="", lc=color1,
        y_guidefontcolor=color1, y_foreground_color_axis=color1, y_foreground_color_text=color1,
        y_foreground_color_border=color1; kw...)
    hline!([0.0], linestyle=:dash, lc=color1, label="")
    vline!([γ_energyequal], linestyle=:dash, lc=:black, label="")
    annotate!(1.05 * γ_energyequal, 0.78 * free_energy_data[1][2], (L"\gamma_c", 12, :black, :center))
    # annotate!(1.05*γ_energyequal, 0.38*free_energy_data[1][2], (L"\gamma_\sharp", 12, :black, :center))

    vline!([γ_sharp], linestyle=:dash, lc=:darkgreen, label="")
    annotate!(1.05 * γ_sharp, 0.38 * free_energy_data[1][2], (L"\gamma_\sharp", 12, :darkgreen, :center))

    # lens!([110, 115], [-0.07, 0.07], inset = (1, bbox(0.1, 0.0, 0.3, 0.3)))
    kw_L1 = (; ylims=(0.0, 2 * maximum(L1_diff_data[i][2] for i in eachindex(L1_diff_data))), y_guidefontcolor=color2, y_foreground_color_axis=color2, y_foreground_color_text=color2,
        y_foreground_color_border=color2, lc=color2)
    plot!(twinx(), L1_diff_data, yaxis=L"$\Vert\rho_\gamma - \rho_{\mathrm{unif}}\Vert_{L^1}$",
        label="", ; kw..., kw_L1...)
    # plot!(twinx(), [γinterval[1], γinterval[1]], [0.0, L1_diff_data[end][2]], label="", lc=color2, linestyle=:dash; kw..., kw_L1..., yaxis=false)
    vline!(twinx(), [γinterval[1]], label="", lc=color2, yaxis=false, linestyle=:dash; kw..., kw_L1...)

    return plot!()
end

function plot_variant2_separated(data, γ_sharp)
    γinterval = [data[end].γ, data[1].γ]
    γ_energyequal = maximum(data[i].γ for i in eachindex(data) if data[i].free_energy >= data[i].free_energy_uniform)

    color1 = :blue
    color2 = :red
    free_energy_data = [(state.γ, state.free_energy - state.free_energy_uniform) for state in data]
    L1_diff_data = [(state.γ, sum(abs.(state.ρstat - ones(length(state.ρstat))))) for state in data]

    kw = (; xlims=(100.0, γinterval[2]), left_margin=10Plots.mm)  # Add left margin

    # Free energy plot
    p1 = plot(free_energy_data, xaxis=L"interaction strength $\gamma$", yaxis=L"$\mathcal{F}(\rho_\gamma) - \mathcal{F}(\rho_{\mathrm{unif}})$", label="", lc=color1,
        y_guidefontcolor=color1, y_foreground_color_axis=color1, y_foreground_color_text=color1,
        y_foreground_color_border=color1; kw...)
    vline!(p1, [γinterval[1]], label="", lc=color2, linestyle=:dash)
    hline!(p1, [0.0], linestyle=:dash, lc=color1, label="")
    vline!(p1, [γ_energyequal], linestyle=:dash, lc=:black, label="")
    annotate!(p1, 1.05 * γ_energyequal, 0.78 * free_energy_data[1][2], (L"\gamma_c", 12, :black, :center))
    vline!(p1, [γ_sharp], linestyle=:dash, lc=:darkgreen, label="")
    annotate!(p1, 1.05 * γ_sharp, 0.38 * free_energy_data[1][2], (L"\gamma_\sharp", 12, :darkgreen, :center))

    # L1 difference plot
    kw_L1 = (; ylims=(0.0, 2 * maximum(L1_diff_data[i][2] for i in eachindex(L1_diff_data))),
        y_guidefontcolor=color2, y_foreground_color_axis=color2, y_foreground_color_text=color2,
        y_foreground_color_border=color2, lc=color2, left_margin=10Plots.mm)
    p2 = plot(L1_diff_data, xaxis=L"interaction strength $\gamma$", yaxis=L"$\Vert\rho_\gamma - \rho_{\mathrm{unif}}\Vert_{L^1}$",
        label="", ; kw..., kw_L1...)
    vline!(p2, [γinterval[1]], label="", lc=color2, linestyle=:dash)
    vline!(p2, [γ_energyequal], linestyle=:dash, lc=:black, label="")
    annotate!(p2, 1.05 * γ_energyequal, 0.78 * maximum(L1_diff_data[i][2] for i in eachindex(L1_diff_data)), (L"\gamma_c", 12, :black, :center))
    vline!(p2, [γ_sharp], linestyle=:dash, lc=:darkgreen, label="")
    annotate!(p2, 1.05 * γ_sharp, 0.38 * maximum(L1_diff_data[i][2] for i in eachindex(L1_diff_data)), (L"\gamma_\sharp", 12, :darkgreen, :center))

    return plot(p1, p2, layout=(2, 1), size=(500, 600))  # Slightly wider to help with label
end

function γ_sharp_linear_stability(p::Params, W::Function; γ_basis=1, n_frequences=200)
    Wfouriermin = minimum(fourier_coefficients(W, p; n_frequences=n_frequences))
    return -p.L / (Wfouriermin * γ_basis)
end

function fourier_coefficients(W::Function, p::Params; n_frequences=200)
    # Compute the Fourier coefficients of W
    return [quadgk(x -> W(x) * cos(k * x), 0, p.L)[1] for k in range(start=2π / p.L, step=2π / p.L, length=n_frequences)]
end

data, γ_sharp = compute_bifurcation()
@save joinpath(path, "bifurcation_data.jld2") data γ_sharp
# # # Load the data
@load joinpath(path, "bifurcation_data.jld2") data γ_sharp


plot_variant2(data, γ_sharp)
savefig(joinpath(path, "bifurcation_diagram.pdf"))

plot_variant2_separated(data, γ_sharp)
savefig(joinpath(path, "bifurcation_diagram_separated.pdf"))

