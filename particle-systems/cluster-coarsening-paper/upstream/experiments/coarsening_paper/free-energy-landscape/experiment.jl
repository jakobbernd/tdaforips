using AggDiff
using Parameters
using Distances
using Plots
using JLD2
using LaTeXStrings
path = Base.@__DIR__

function compute_energy_landscape()
    M = 201
    M_d = 101
    masses = collect(range(0.0, 1.0, length=M))
    distances = collect(range(0.0, 1.0, length=M_d))
    free_energies = zeros(M, M_d)

    p = Params(N=2^9)
    ρ = zeros(p.N)

    ℓ::Float64 = 0.1
    γ::Float64 = 500
    W(x) = W_HK(x, γ, ℓ)
    prob = Problem(p, ρ, W; normalizeW=false)

    for (i_m, m1) in enumerate(masses)
        for (i_d, dist) in enumerate(distances)
            m2 = 1.0 - m1
            ρ = multi_clustered_state([m1, m2], [0.25, 0.25 + dist], γ, ℓ, p)
            free_energies[i_m, i_d] = calc_free_energy(ρ, conv(ρ, prob), p)
        end
    end
    return masses, distances, free_energies
end
masses, distances, free_energies = compute_energy_landscape()
# heatmap(masses, distances, free_energies, xlabel="mass cluster 1", ylabel="distance between clusters", colorbar_title="Free Energy", dpi=1000, size=(800,800), logz=true)

# surface(masses, distances, free_energies, xlabel="mass cluster 1", ylabel="distance between clusters", zlabel="Free Energy", colorbar_title="Free Energy", dpi=1000, size=(800,800), logz=false)

# contour(masses, distances, free_energies, xlabel="mass cluster 1", ylabel="distance between clusters", title="Free Energy Contours", colorbar_title="Free Energy", dpi=1000, size=(800,800))

clims = extrema(free_energies)
# free_energies = log.(clims[2] .- free_energies .+ 0.00001)
# clims = extrema(free_energies)
heatmap(
    masses, distances, free_energies',
    xlabel="mass of first cluster",
    ylabel="distance between clusters",
    colorbar_title="Free Energy",
    dpi=1000,
    # size=(800, 800),
    # logz=true,
    clims=clims, colorbar=false
)
p1 = contour!(
    masses, distances, free_energies',
    # levels=[clims[2] - 3.0^(-i) for i in -9:8],
    # levels=[clims[2] - 2.0^(-i) for i in -5:6],
    levels=12,
    linewidth=1.5,
    color=:black,
    right_margin=0Plots.mm
)

p2 = plot(
    masses, distances, free_energies',
    st=:surface,
    xlabel="mass of first cluster     ",
    ylabel=" distance between\nclusters",
    zlabel="free energy",
    dpi=1000,
    clims=clims, colorbar=false,
    left_margin=0Plots.mm,
    right_margin=15Plots.mm
)

h2 = plot([0], [0], zcolor=[1.0], clims=clims,
    xlims=(1, 4), xshowaxis=false, yshowaxis=false, colorbar_title="free energy", grid=false,
    legend=false,
    colorbar=true,
    background_color_subplot=:transparent, markerstrokecolor=:transparent, framestyle=:none)


l = @layout [grid(1, 2) a{0.05w}]
p_all = plot(p1, p2, h2, layout=l, size=(1200, 500), margin=5Plots.mm, dpi=1000)
savefig(joinpath(path, "free_energy_landscape.png"))

# plot(distances, max.(free_energies[ceil(Int, length(masses)/2), :], clims[2]-0.0004), xlabel="distance between clusters", ylabel="Free Energy", dpi=1000, linewidth=2.0)

free_energies_transformed = -log.(clims[2] .- free_energies .+ 1e-10)
p3 = plot(
    masses, distances, free_energies_transformed',
    st=:surface,
    xlabel="mass of first cluster     ",
    ylabel=" distance between\nclusters",
    zlabel=L"",
    dpi=1000,
    # size=(800, 800),
    # logz=true,
    clims=extrema(free_energies_transformed), colorbar=true, c=:viridis,
    left_margin=0Plots.mm,
    right_margin=15Plots.mm
)
p2 = plot(p2, colorbar=true)
plot(p2, p3, layout=(1, 2), size=(1200, 500), margin=5Plots.mm, dpi=1000)
savefig(joinpath(path, "free_energy_landscape_both.png"))