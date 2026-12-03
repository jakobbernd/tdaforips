# particles_coalescence.jld2 -> particles_coalescence.npz   positions (nt, J)
# SG.jld2                    -> SG.npz                      density (nt, N)
# plus the embedding [0, 1) -> S¹ ⊂ R² and the lift of the density to a grid.
# Fields are stored as (M, M, nt); in Python: d["field"].transpose(2, 0, 1).

using JLD2
using NPZ
using AggDiff            # JLD2 needs the stored types
import SciMLBase         # for the (stripped) ODESolution

path = joinpath(Base.@__DIR__, "..", "runs", "cluster-coarsening-paper")

# --- loading ---

"X[k, i] = position of particle i at time t[k], shape (nt, J)."
function load_particles(file; key="sol")
    sol = jldopen(file, "r") do f
        f[key]
    end
    return collect(sol.t), permutedims(reduce(hcat, sol.u))
end

"R[k, n] = ρ in cell n at time t[k], shape (nt, N)."
function load_density(file)
    jldopen(file, "r") do f
        tsteps = f["tsteps"]
        N      = f["N"]
        dx     = f["dx"]
        T      = collect(f["T"])[1:tsteps]
        ρdata  = f["ρdata"][:, 1:tsteps]
        x      = haskey(f, "x") ? collect(f["x"]) :
                                  collect(((0:N-1) .+ 0.5) ./ N)

        extras = Dict{String,Any}()
        for k in ("free_energy", "dissipation")
            haskey(f, k) && (extras[k] = collect(f[k])[1:tsteps])
        end
        haskey(f, "ρstat") && (extras["rho_stat"] = collect(f["ρstat"]))
        if haskey(f, "effective_potential")
            V = f["effective_potential"]
            extras["effective_potential"] =
                permutedims(V[:, 1:min(size(V, 2), tsteps)])
        end
        for k in ("free_energy_stat", "dissipation_stat")
            haskey(f, k) && (extras[k] = [Float64(f[k])])
        end
        return T, permutedims(ρdata), x, dx, extras
    end
end

# --- geometry: [0, 1) -> S¹ ⊂ R² ---

"θ = 2πu -> (cos θ, sin θ), appended as a last axis of size 2."
function to_circle(u::AbstractArray; r=1.0)
    θ = 2π .* u
    return cat(r .* cos.(θ), r .* sin.(θ); dims=ndims(u) + 1)
end

"Density as a radially modulated closed curve, (nt, N, 2)."
function density_to_circle(R::AbstractMatrix, x::AbstractVector; r0=1.0, h=0.5)
    θ = 2π .* x
    rad = r0 .+ h .* (R ./ maximum(R))
    return cat(rad .* cos.(θ)', rad .* sin.(θ)'; dims=3)
end

"""
    lift_to_plane(R, x; M, L, r0, σr, mass_normalized, Tel) -> (F, ξ)

Lift ρ(t, ·) to an M×M grid on [-L, L]²:  f(t, y) = ρ(t, θ(y)/2π) · g(|y|),  g = N(r0, σr²).
`F` has shape (M, M, nt) with F[jy, jx, k].
"""
function lift_to_plane(R::AbstractMatrix, x::AbstractVector;
                       M::Int=320, L=1.35, r0=1.0, σr=0.02,
                       mass_normalized::Bool=false, Tel::Type=Float32)
    return _lift_to_plane(R, M, Float64(L), Float64(r0), Float64(σr),
                          mass_normalized, Tel)
end

function _lift_to_plane(R::AbstractMatrix, M::Int, L::Float64, r0::Float64,
                        σr::Float64, mass_normalized::Bool,
                        ::Type{Tel}) where {Tel<:AbstractFloat}
    nt, N = size(R)
    ξ = collect(range(-L, L, M))
    gn = 1 / (sqrt(2π) * σr)

    idx0 = Matrix{Int32}(undef, M, M)
    idx1 = Matrix{Int32}(undef, M, M)
    wang = Matrix{Float64}(undef, M, M)
    wrad = Matrix{Float64}(undef, M, M)

    @inbounds for jx in 1:M, jy in 1:M
        px, py = ξ[jx], ξ[jy]
        r = hypot(px, py)
        u = mod(atan(py, px) / (2π), 1.0)
        s = u * N + 0.5                          # cell centres x_n = (n-0.5)/N
        i0 = floor(Int, s)
        idx0[jy, jx] = mod1(i0, N)
        idx1[jy, jx] = mod1(i0 + 1, N)
        wang[jy, jx] = s - i0
        g = gn * exp(-(r - r0)^2 / (2σr^2))
        wrad[jy, jx] = mass_normalized ? (r > 1e-6 ? g / (2π * r) : 0.0) : g
    end

    F = Array{Tel}(undef, M, M, nt)
    @inbounds for k in 1:nt
        ρ = @view R[k, :]
        for jx in 1:M, jy in 1:M          # jy innermost: contiguous
            w = wang[jy, jx]
            ρi = (1 - w) * ρ[idx0[jy, jx]] + w * ρ[idx1[jy, jx]]
            F[jy, jx, k] = Tel(ρi * wrad[jy, jx])
        end
    end
    return F, ξ
end

"""
    empirical_density(Xw, N; σ) -> (nt, N)

Empirical density of the particles on the PDE grid, smoothed periodically with a
Gaussian of width σ; normalised like ρdata (∑ρ·dx = 1).
"""
function empirical_density(Xw::AbstractMatrix, N::Int; σ=0.012)
    nt, J = size(Xw)
    dx = 1 / N
    d = [min(abs(k), N - abs(k)) * dx for k in 0:N-1]
    ker = exp.(-d .^ 2 ./ (2σ^2))
    ker ./= sum(ker) * dx

    R = zeros(Float64, nt, N)
    hist = zeros(Float64, N)
    @inbounds for k in 1:nt
        fill!(hist, 0.0)
        for i in 1:J
            n = mod1(floor(Int, Xw[k, i] * N) + 1, N)
            hist[n] += 1 / (J * dx)
        end
        for m in 1:N
            hm = hist[m]
            hm == 0 && continue
            for n in 1:N
                R[k, n] += hm * ker[mod1(n - m + 1, N)] * dx
            end
        end
    end
    return R
end

"Index stride that leaves at most nmax frames."
thin(nt, nmax) = 1:max(1, cld(nt, nmax)):nt

# --- 1) particles ---
t_p, X = load_particles(joinpath(path, "particles_coalescence.jld2"))
Xw = mod.(X, 1.0)

npzwrite(joinpath(path, "particles_coalescence.npz"), Dict(
    "t"                 => t_p,             # (nt,)
    "positions"         => X,               # (nt, J) raw
    "positions_wrapped" => Xw,              # (nt, J) in [0,1)
    "theta"             => 2π .* Xw,        # (nt, J)
    "xy"                => to_circle(Xw),   # (nt, J, 2)
    "J"                 => [size(X, 2)],
))

# --- 2) density ---
t_d, R, x, dx, extras = load_density(joinpath(path, "SG.jld2"))
N = length(x)

M, L, σr = 320, 1.35, 0.02
@time F, ξ = lift_to_plane(R, x; M=M, L=L, σr=σr)

out = Dict{String,Any}(
    "t"             => t_d,                        # (nt,)
    "density"       => R,                          # (nt, N), ∑ρ·dx = 1
    "x"             => x,                          # (N,)
    "dx"            => [dx],
    "theta"         => 2π .* x,
    "xy_grid"       => to_circle(x),               # (N, 2)
    "xy_density"    => density_to_circle(R, x),    # (nt, N, 2)
    "field"         => F,                          # (M, M, nt)
    "field_grid"    => ξ,                          # (M,)
    "field_extent"  => [-L, L, -L, L],
    "field_sigma_r" => [σr],
)
merge!(out, extras)
npzwrite(joinpath(path, "SG.npz"), out)

# --- 3) particles as a field (thinned, otherwise several hundred MB) ---
sel = thin(length(t_p), 300)
Rp = empirical_density(Xw[sel, :], N; σ=0.012)
Fp, _ = lift_to_plane(Rp, x; M=M, L=L, σr=σr)

npzwrite(joinpath(path, "particles_field.npz"), Dict(
    "t"            => t_p[sel],
    "density"      => Rp,                    # (nt', N)
    "xy"           => to_circle(Xw[sel, :]), # (nt', J, 2)
    "x"            => x,
    "field"        => Fp,                    # (M, M, nt')
    "field_grid"   => ξ,
    "field_extent" => [-L, L, -L, L],
))

# --- diagnostics ---
println("particles: ", size(X), "  frames in the field: ", length(sel))
println("density  : ", size(R), " -> field ", size(F),
        " (", round(sizeof(F) / 2^20, digits=1), " MiB), ",
        "particle field ", round(sizeof(Fp) / 2^20, digits=1), " MiB")
println("∫ρ dx PDE       (min/max): ", extrema(sum(R,  dims=2) .* dx))
println("∫ρ dx particles (min/max): ", extrema(sum(Rp, dims=2) .* dx))
println("max ρ: PDE ", round(maximum(R), digits=2),
        ", particles ", round(maximum(Rp), digits=2))