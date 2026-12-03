export compute_solution
import NLsolve: fixedpoint
import JLD2: @save
import ProgressMeter: Progress, ProgressMeter
import Parameters: @unpack

struct Solution
    ρdata::Array{Float64}
    ρstat::Array{Float64}
    free_energy::Array{Float64}
    dissipation::Array{Float64}
    T::Array{Float64}
    tsteps::Int
end

function ρ_update_SG!(ρ::Vector{Float64}, ρ_previous::Vector{Float64}, J::Vector{Float64}, dt, prob::Problem)
    # J: Scharfetter-Gummel flux approximation
    @unpack N, dx, κ, τ = prob.p
    V = conv((ρ .+ ρ_previous) / 2, prob) # see (2.4)
    for k in 1:N
        j = mod1(k + 1, N)
        J[k] = θκ(ρ[k], ρ[j], V[k] - V[j], prob.p)
        j = mod1(k - 1, N)
        J[k] += θκ(ρ[k], ρ[j], V[k] - V[j], prob.p)
    end
    ρ = ρ_previous .- τ * dt / dx .* J
end

function ρ_update_upwind!(ρ::Vector{Float64}, ρ_previous::Vector{Float64}, J::Vector{Float64}, dt, prob::Problem)
    V = conv((ρ .+ ρ_previous) / 2, prob)
    for k in 1:N
        j = mod1(k + 1, N)
        gV = p.κ * (logPos(ρ[k]) - logPos(ρ[j])) + V[k] - V[j]
        J[k] = gV > 0 ? ρ[k] * gV : ρ[j] * gV
        j = mod1(k - 1, N)
        gV = p.κ * (logPos(ρ[k]) - logPos(ρ[j])) + V[k] - V[j]
        J[k] += gV > 0 ? ρ[k] * gV : ρ[j] * gV
    end
    ρ = ρ_previous .- τ * dt / dx .* J
end

function compute_solution(prob::Problem; path=".")
    p = prob.p
    prefix = String(p.method)
    filename = joinpath(path, "$prefix.jld2") # save data to this file
    ρ0 = prob.ρ0
    @unpack N, N2, x, dx, dt0, tmax, tsteps, tsteps_stationary, adapt_time, max_scale_up, dt_scale_up, dt_scale_down, iter_scale_up, iter_scale_down, ftol_evolution, close_to_stationary, fixpoint_method, κ = p
    dt = dt0 # current adaptive time step

    # compute stationary solution
    solstat = calculate_stat_sol(prob)
    ρstat = solstat.ρstat
    free_energy_stat = solstat.free_energy
    dissipation_stat = solstat.dissipation

    free_energy_uniform = calc_free_energy(ones(N), conv(ones(N), prob), p)
    println("Free Energy uniform solution    : ", free_energy_uniform)
    # usually, F0 will be the gloal minimum of the free energy
    F0 = min(free_energy_stat, free_energy_uniform)

    # initialize arrays
    J = Array{Float64}(undef, N)
    V = Array{Float64}(undef, N)
    effective_potential = Array{Float64}(undef, (N, tsteps)) # TODO: do not preallocate so much, resize later on demand
    free_energy = Array{Float64}(undef, (tsteps))
    dissipation = Array{Float64}(undef, (tsteps))
    T = Array{Float64}(undef, tsteps) # time points
    ρdata = Array{Float64}(undef, (N, tsteps))
    ρdata[:, 1] = ρ0
    stationary_steps = 0



    V0 = conv(ρ0, prob)
    free_energy[1] = calc_free_energy(ρ0, V0, p)
    println("Free energy initial condition   : ", free_energy[1])
    dissipation[1] = calc_dissipation(ρ0, V0, p)
    println("Dissipation initial condition   : ", dissipation[1])
    effective_potential = effective_potential[:, 1:tsteps]

    LipW = max(maximum(abs.(diff(prob.WW))) / dx, 1)
    println("Parameters")
    println("tsteps : ", tsteps)
    println("AdaptT : ", adapt_time)
    println("log2(N): ", log2(N))
    println("κ      : ", κ)
    println("LipW   : ", LipW)
    println("dx     : ", dx)
    println("dt    : ", dt)

    progress = Progress(tsteps - 1; desc="Computing solution...", dt=0.5, showspeed=true)
    T[1] = 0
    i = 2
    try
        while true
            if p.method == :SG
                ρUpdate = ρ -> ρ_update_SG!(ρ, ρdata[:, i-1], J, dt, prob)
            elseif p.method == :Upwind
                ρUpdate = ρ -> ρ_update_upwind!(ρ, ρdata[:, i-1], J, dt, prob)
            end

            res = fixedpoint(ρUpdate, ρdata[:, i-1]; method=fixpoint_method, ftol=ftol_evolution)
            if res.f_converged
                ρdata[:, i] = res.zero
                if adapt_time
                    if res.iterations >= iter_scale_down
                        dt /= dt_scale_down
                    elseif res.iterations <= iter_scale_up && dt / dt0 <= max_scale_up
                        dt *= dt_scale_up
                    end
                end
            else
                println("\n\n\n\n\n\n\n\n\nNot converged! Maybe decrease the initial timestep dt0. Aborting...")
                tsteps = i - 1
                break
            end

            V = conv((ρdata[:, i] .+ ρdata[:, i-1]) ./ 2, prob)
            # TODO: replace this by   V = conv(ρdata[:, i], prob) ??
            free_energy[i] = calc_free_energy(ρdata[:, i], V, p)
            dissipation[i] = calc_dissipation(ρdata[:, i], V, p)
            effective_potential[:, i] = conv(ρdata[:, i], prob)

            T[i] = T[i-1] + dt
            if abs(free_energy[i] - F0) <= close_to_stationary# || abs(free_energy[i] - free_energy[i-1]) <= eps(1.0) #|| dissipation[i] <= eps(1.0)
                stationary_steps += 1
                if stationary_steps >= tsteps_stationary # || T[i]>TMax # 
                    println("\n\n\n\n\n\n\n\n\nClose to stationary solution. Stopping...")
                    tsteps = i
                    break
                end
            end
            if i >= tsteps
                break
            elseif T[i] >= tmax
                println("\n\n\n\n\n\n\n\n\nReached maximal time $tmax. Stopping...")
                tsteps = i
                break
            end
            ProgressMeter.next!(progress; showvalues=[(:i, i), (:T, T[i]),
                (:Iterations, res.iterations),
                (:dt, dt), (:dt_dt0, dt / dt0), (:FreeEnergyGap, free_energy[i] - F0), (:numDissipation, free_energy[i-1] - free_energy[i]), (:dissipation, dissipation[i]), (:L1diff_ρ_ρprevious, sum(abs.(ρdata[:, i] - ρdata[:, i-1]))),
                (:stationary_steps, stationary_steps)])
            i += 1
        end
    catch e
        tsteps = i - 1
        println("\n\n\n\n\n\n\n\n\nWould you like to save the data? (y/n) (first type ' ' and hit ENTER)") # due to bug with vscode
        response = readline()
        println("Response: '$response'")
        if !(lowercase(response) in ["y", "yes"])
            throw(e)
        end
    end

    # resize arrays to actual size
    effective_potential = effective_potential[:, 1:tsteps]
    resize!(free_energy, tsteps)
    resize!(dissipation, tsteps)
    resize!(T, tsteps)
    ρdata = ρdata[:, 1:tsteps]

    @save filename κ prob prefix tsteps N dx x dt0 T ρdata free_energy dissipation ρstat free_energy_stat dissipation_stat effective_potential
    return Solution(ρdata, ρstat, free_energy, dissipation, T, tsteps)
end



