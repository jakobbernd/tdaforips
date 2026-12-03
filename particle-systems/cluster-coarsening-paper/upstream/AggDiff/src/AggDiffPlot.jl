export generate_plots, plot_masses_of_clusters, get_masses_of_clusters
import JLD2: @load
import LaTeXStrings: @L_str
import Plots: Plots, plot, plot!, plotlyjs, gr, cgrad, contourf, savefig, default, title!, twinx, heatmap, scatter, yticks!, hline, palette
import Interact: @manipulate, checkbox, slider
#pyplot()

# if save = true, save plots to files
# if save = false, show plots in plotlyjs # TODO currently does not work in vscode julia REPL

function generate_plots(; method="SG", save=false, html=false, path=".", tmax=Inf, cmap=nothing, ext="png")
    if save
        gr()
        default(show=false)
    else
        default(show=true)
        plotlyjs()
    end

    function savefig(filename)
        if save
            plot!(dpi=1000) # does not affect the save figure in case of ext=.pdf
            Plots.savefig(filename)
        else
            title = split(filename, ".")[1]
            plot!(twinx(), title=title)
        end
    end

    if cmap === nothing
        cmap = cgrad(:thermal, scale=:exp)
        # cmap=cgrad(
        #     :default,
        #     rev=true,
        #     scale=:exp
        # )
    end

    data_fname = joinpath(path, "$method.jld2")
    println("Plotting data from ", data_fname)

    @load data_fname κ prefix tsteps N x dx dt0 T ρdata free_energy ρstat free_energy_stat effective_potential dissipation

    ρdata /= N
    ρstat /= N

    # println("L∞(terminal-initial state): ", maximum(abs.(ρdata[:, tsteps] .- ρdata[:, 1])))

    prefix = joinpath(path, prefix)
    if html
        if !isdir(joinpath(path, "html"))
            mkdir(joinpath(path, "html"))
        end
        plotlyjs()
        ext = "html"
    end

    if tmax < Inf
        # println(argmin(abs.(T .- tmax)))
        tsteps = min(tsteps, argmin(abs.(T .- tmax)))
    end
    T = T[1:tsteps]

    # max after possible burn in from diracs
    ρMax = maximum(ρdata[:, max(1, trunc(Int, tsteps / 10)):tsteps])
    eff_pot_max = maximum(effective_potential[:, max(1, trunc(Int, tsteps / 10)):tsteps])

    plot(T, width=2, label="time", xlabel="steps", legend=true)
    plot!(vcat([0], diff(T)), width=2, label="diff T", c=:orange)
    plot!(dt0 * ones(tsteps), width=2, label="dt0", c=:red)
    savefig(prefix * "-steps_to_time." * ext)

    scatter(log.(max.(free_energy[1:tsteps] .- free_energy_stat, eps(1.0))), width=2, xlabel="time steps (totally $(length(T))", ylabel="log free energy")
    savefig(prefix * "-free-energy-steps." * ext)

    scatter(T, log.(max.(free_energy[1:tsteps] .- free_energy_stat, eps(1.0))), width=2, xlabel="time", ylabel="log free energy")
    savefig(prefix * "-free-energy." * ext)

    scatter(T, dissipation[1:tsteps], width=2, xlabel="time", ylabel="dissipation")
    savefig(prefix * "-dissipation." * ext)

    plot(T, x, ρdata[:, 1:tsteps], st=:surface, ylabel="space", xlabel="time", c=cmap, zlim=(0, ρMax), opacity=0.8)
    savefig(prefix * "-time-evolution." * ext)

    LEVELS = vcat([0], exp.(range(-2, length=20, stop=log(ρMax*N)))./N)
    contourf(T, x, ρdata[:, 1:tsteps], levels=LEVELS, c=cmap, clim=(0, ρMax), ylabel="space", xlabel="time")
    savefig(prefix * "-time-contour." * ext)

    heatmap(T, x, ρdata[:, 1:tsteps], c=cmap, ylabel="space", xlabel="time")
    savefig(prefix * "-time-heatmap." * ext)

    heatmap(T, x, effective_potential[:, 1:tsteps], c=cmap, zlim=(0, eff_pot_max))
    savefig(prefix * "-effective-potential-heatmap." * ext)

    Slices = 6
    TSlice = trunc(Int, tsteps / Slices)
    TSliceIndex = 1:TSlice:tsteps
    plot(x, ρdata[:, TSliceIndex], ylim=(0, ρMax), palette=:berlin10, xlabel="space", ylabel="time")
    savefig(prefix * "-time-slices." * ext)

    plot(x, effective_potential[:, TSliceIndex], ylim=(0, eff_pot_max), palette=:berlin10, xlabel="space", ylabel="time")
    savefig(prefix * "-effective-potential-time-slices." * ext)

    plot(x, ρstat, xlabel="space", ylabel=L"$\rho_{\rm{stat}}$", width=2)
    savefig(prefix * "-stat." * ext)

    #=
    anim = @animate for i ∈ 1:tsteps
        plot(x,ρdata[:,i], width=2, dpi=300)
    end
    gif(anim, "plot1d-anim.gif", fps = 30)
    =#
end

function get_masses_of_clusters(path, time_to_compute_clusters_at; tmax=Inf, min_factor=20, intervals=nothing, positions0=nothing)
    @load joinpath(path, "SG.jld2") κ prefix tsteps N x dx dt0 T ρdata free_energy ρstat free_energy_stat effective_potential prob

    if tmax < Inf
        tsteps = min(tsteps, argmin(abs.(T .- tmax)))
    end
    T = T[1:tsteps]
    ρdata = ρdata[:, 1:tsteps]

    if positions0 !== nothing
        intervals = cluster_intervals_from_positions(positions0)
    end

    if intervals === nothing
        time_index = max(1, argmin(abs.(T .- time_to_compute_clusters_at)))
        println("Calculating clusters at time $time_to_compute_clusters_at (index $time_index)")

        close_to_minimum = min_factor * minimum(ρdata[:, time_index]) .< ρdata[:, time_index]
        intervals = []
        for i in 1:length(close_to_minimum)-1
            if (close_to_minimum[i] && !close_to_minimum[i+1]) || (!close_to_minimum[i] && close_to_minimum[i+1])
                push!(intervals, i)
            end
        end
        intervals = [intervals[i:i+1] for i in 1:2:length(intervals)-1]
    else
        intervals = [[max(1, round(Int, interval[1] * N)), min(N, round(Int, interval[2] * N))] for interval in intervals]
    end
    if intervals == []
        println("No clusters found")
        return
    end
    cluster_masses = [sum(ρdata[interval[1]:interval[2], :], dims=1)' / prob.p.N for interval in intervals]
    return intervals, cluster_masses, T, x
end

function plot_masses_of_clusters(path, time_to_compute_clusters_at, args...; tmax=Inf, min_factor=20, intervals=nothing, oneplot=true, total_mass_of_clusters=false, kwargs...)
    intervals, cluster_masses, T, x = get_masses_of_clusters(path, time_to_compute_clusters_at; tmax=tmax, min_factor=min_factor, intervals=intervals)
    function cluster_label(i, interval)
        # return "density in interval [$(round(x[interval[1]], digits=2)),$(round(x[interval[2]], digits=2))]"
        return "mass of cluster $(i)"
    end
    if oneplot
        plot()
        for (i, interval) in enumerate(intervals)
            plot!(T, cluster_masses[i], label=cluster_label(i, interval), xlabel="time", ylabel="mass", palette=collect(palette(:tab10)))
        end
        if total_mass_of_clusters
            plot!(T, sum(cluster_masses), label="total mass of clusters", xlabel="time", ylabel="mass")
        end
        return plot!(args...; kwargs...)
    else
        plots = []
        for (i, interval) in enumerate(intervals)
            push!(plots, plot(T, cluster_masses[i], label=
                cluster_label(i, interval), xlabel="time", ylabel="mass", legend=:outertopright))
        end
        if total_mass_of_clusters
            push!(plots, plot(T, sum(cluster_masses), label="total mass of clusters", xlabel="time", ylabel="mass"))
        end
        return plot(plots..., args..., layout=(length(plots), 1); kwargs...)
    end
end

