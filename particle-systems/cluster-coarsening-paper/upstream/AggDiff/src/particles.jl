export simulate_particles, plot_particles
import DifferentialEquations: ODEProblem, SDEProblem, solve, EM, BS3, VectorContinuousCallback, DiscreteCallback
import Plots: scatter, plot, grid

function simulate_particles(∇W, J::Integer; noise::Bool=true, tmax=0.05, ϵ::Float64=1e-4, u₀=nothing, dt=nothing)
    if dt === nothing
        dt = tmax / 500
    end
    if u₀ === nothing
        u₀ = collect(range(0.0, 1.0 - 1.0 / J, J))
    end
    tspan = (0.0, tmax)
    function f!(du, u, J, t)
        for i in eachindex(u)
            du[i] = -1 / J * sum(
                sign(u[i] - u[j]) * ∇W(mod(abs(u[i] - u[j]), 1.0)) for j in 1:J)
        end
        nothing
    end

    # event handling for periodic boundary conditions
    function condition(u, t, integrator)
        return maximum(u) > 1.0 + ϵ || minimum(u) < -ϵ
    end

    function affect!(integrator)
        for i in eachindex(integrator.u)
            integrator.u[i] = mod(integrator.u[i], 1.0)
        end
    end

    cb = DiscreteCallback(condition, affect!)

    if noise
        function g!(du, u, J, t)
            du .= sqrt(2)
            nothing
        end
        prob = SDEProblem(f!, g!, u₀, tspan, J, callback=cb)
        # sol = solve(prob, EM(), reltol=1e-2, abstol=1e-2, dt=tmax/50)
        sol = solve(prob, EM(), dt=dt)
        return sol
    else
        prob = ODEProblem(f!, u₀, tspan, J, callback=cb)
        # sol = solve(prob, BS3(), reltol=1e-2, abstol=1e-2)
        sol = solve(prob)
        return sol
    end
end

function calc_microscopic_interaction_energy(trajectory, W)
    tsteps = length(trajectory)
    N = length(trajectory[1])
    energy = zeros(tsteps)
    for t in 1:tsteps
        for i in 1:N
            for j in 1:N
                energy[t] += 1 / (2 * N^2) * W(trajectory[t][i] - trajectory[t][j])
            end
        end
    end
    return energy
end

function plot_particles(sol, W; plot_energy=true, plot_lines=true)
    if plot_lines
        # it would be more natural to use plot(sol, ...), but then sharing the time axis does not work when plotting the interaction energy below
        p1 = plot(sol.t, sol', label="", linewidth=1.0, ylims=(0, 1),
            xlabel="time", ylabel="particles", framestyle=:box)
    else
        p1 = scatter(sol.t, sol', label="", markersize=1.0, ylims=(0, 1),
            markerstrokewidth=0, xlabel="time", ylabel="particles", framestyle=:box)
    end
    if plot_energy
        energy = calc_microscopic_interaction_energy(sol.u, W)
        p2 = plot(sol.t, energy, label="interaction energy", xlabel="time", ylabel="interaction energy", linewidth=2.0, legend=false)
        return plot(p1, p2, layout=grid(2, 1, heights=[0.7, 0.3]), size=(800, 600), link=:x, xlims=(0, sol.t[end]))
    else
        return plot(p1, xlims=(0, sol.t[end]))
    end
end