export W_HK, ∇W_HK, w_HK, ∇w_HK, W_square, w_square, W_locrep, w_locrep, W_piecewiseparabola, w_piecewiseparabola, wprimeprime_piecewiseparabola, Δ_piecewiseparabola, W_HK_decay_variant, w_HK_decay_variant

"""
    @wrap_W newname, w

    Defines a rescaled periodized potential W_{γ, ℓ} from w.
    Defines `newname(x, γ, ℓ, args...; kwargs...) = γ * ℓ * w((mod(x - 0.5, 1) - 0.5) / ℓ, args...; kwargs...)`.
"""
macro define_W_from_w(newname, w)
    quote
        function $(esc(newname))(x, γ, ℓ, args...; kwargs...)
            γ * ℓ * $(esc(w))((mod(x - 0.5, 1) - 0.5) / ℓ, args...; kwargs...)
        end
    end
end

# Hegselmann-Krause prototype
w_HK(x) = abs(x) < one(1) ? (x^2 - one(x)) / 2 : zero(x)
@define_W_from_w W_HK w_HK
∇w_HK(x) = abs(x) < one(1) ? x : zero(x)
∇W_HK(x, γ, ℓ) = γ * ∇w_HK((mod(x - 0.5, 1) - 0.5) / ℓ)

w_square(x) = (x^2 - one(x)) / 2
@define_W_from_w W_square w_square

# potential which is a perturbation of w_HK that is locallly repulsive (via a) and changes the parabola to a higher order x^α (via b)
w_locrep(x, a, b, α) = abs(x) < one(1) ? (((1 - b) * x^2 + b * abs(x)^α - 1) - a * (cos(3 * π * x) + 1)) / (2 * (1 + 2 * a)) : zero(x)
@define_W_from_w W_locrep w_locrep

### some potentials from the Garnier, Papanicolau and Yang paper

function ∇w_piecewiseparabola(x, α::Float64, β::Float64, a::Float64)
    if abs(x) <= a
        return α * x
    elseif abs(x) <= one(x)
        return β * x
    else
        return zero(x)
    end
end
# second derivative at zero
function wprimeprime_piecewiseparabola(α::Float64, β::Float64, a::Float64)
    return α
end
function Δ_piecewiseparabola(α::Float64, β::Float64, a::Float64)
    return α * a^2 / 2 - β * (a^2 - 1.0) / 2
end

function w_piecewiseparabola(x, α, β, a)
    if abs(x) <= a
        return α * (x^2 - a^2) / 2 + β * (a^2 - one(x)) / 2
    elseif abs(x) <= one(x)
        return β * (x^2 - 1) / 2
    else
        return zero(x)
    end
end
@define_W_from_w W_piecewiseparabola w_piecewiseparabola

# values studied in the paper: α = 3, α = 6
∇w_HK_decay_variant(x, α) = abs(x) < one(1) ? x * (1 - abs(x))^α : zero(x)
w_HK_decay_variant(x, α) = abs(x) < one(1) ? (1 - abs(x))^(α + 2) / (α + 2) - (1 - abs(x))^(α + 1) / (α + 1) : zero(x)
@define_W_from_w W_HK_decay_variant w_HK_decay_variant

