export Params, Problem
import Parameters: @with_kw, @unpack

@with_kw struct Params
    ### Numerical Parameters
    L::Float64 = 1.0 # size of torus TODO: still needs to be implemented
    tsteps::Int = 2^12 # number of time steps # TODO: dynamically allocate memory instead
    tsteps_stationary::Int = 10 # number of close to stationary steps until stopping
    tmax::Float64 = Inf # maximal physical time
    N::Int = 2^7 # number of spatial grid points (needs to be even!)
    @assert mod(N, 2) == 0 && N >= 4
    N2::Int = N ÷ 2
    dx::Float64 = 1.0 / N # spatial discretization
    dt0::Float64 = dx # initial time step
    adapt_time::Bool = true # enable or disable adaptive time stepping
    max_scale_up::Int = 100 # maximal upscaling factor
    dt_scale_up::Float64 = 1.1 # elastic time factor
    dt_scale_down::Float64 = 1.5 # elastic time factor
    iter_scale_up::Int = 2 # if iter <= iter_scale_up, increase dt by dt_scale_up (iter=number of iterations of fixpoint solver)
    iter_scale_down::Int = 4 # if iter >= iter_scale_down, decrease dt by dt_scale_down
    ftol_stationary::Float64 = 1e-12 # tolerance in fixedpoint solver for stationary problem
    ftol_evolution::Float64 = 1e-8 # tolerance in fixedpoint solver for evolutionary problem
    close_to_stationary::Float64 = 1e-14 # stop if close to stationary in terms of free energy difference
    fixpoint_method::Symbol = :newton # anderson is faster, but needs more careful choice of timestep, also does not reach low error bounds for free energy
    method::Symbol = :SG # :SG or :Upwind
    @assert method in [:SG, :Upwind]

    ### Physical Parameters
    κ::Float64 = 1.0 # diffusion strength / noise level TODO: Needs still to be properly implemented
    # κ=1.0 and ℓ=0.2 shows discontinuous phase transition

    # Derived quantities
    τ::Float64 = 1 / dx   # surface of neighbors divided by distance of centers
    x = range(0, 1, length=N + 1)[1:N] # remove endpoint
end

function computeWW(W, N, dx; normalizeW=true)
    WW = [W(dx * i) for i = 0:N-1]
    if normalizeW
        # # make WW mean zero for normalization  
        WW .-= sum(WW) / N
    end
    return WW
end

struct Problem
    p::Params
    ρ0::Array{Float64} # Initial condition
    # do not store funcition W, since it is not serializable
    WW::Array{Float64}
    function Problem(p::Params, ρ0::Array{Float64}, W::Function; normalizeW=true)
        println("Predicted number of initial clusters: ", predicted_n_initial_clusters(p, W))
        WW = computeWW(W, p.N, p.dx; normalizeW=normalizeW)
        ρ0 = ρ0 ./ (sum(ρ0) * p.dx)
        new(p, ρ0, WW)
    end
end
