# Compare TenferroLux (Tenferro AD) against Zygote on the same Lux model.
using Test
using Lux, Random, Zygote
using TenferroLux
using TenferroLux: withgradient

# Fixed random weights with the structure of a (possibly nested) model output.
_weights(rng, y::AbstractArray{<:AbstractFloat}) = randn(rng, eltype(y), size(y))
_weights(rng, y::Union{Tuple,AbstractVector{<:AbstractArray}}) = map(v -> _weights(rng, v), y)
_weights(rng, y) = nothing

# A scalar loss with nontrivial cotangents: sum of ⟨ŷ, w⟩ over all outputs.
_wsum(y, ::Nothing) = 0
_wsum(y, w::AbstractArray{<:Number}) = sum(y .* w)
_wsum(y, w::Union{Tuple,AbstractVector{<:AbstractArray}}) = mapreduce(_wsum, +, y, w)

function objective(model, ps, st, (x, w))
    y, stₙ = model(x, ps, st)
    return _wsum(y, w), stₙ, (;)
end

# Recursive comparison of gradients/states; `nothing` (Zygote) matches zeros.
_compare(a::AbstractArray{<:Number}, b::AbstractArray{<:Number}; kw...) =
    size(a) == size(b) && isapprox(a, b; kw...)
_compare(a::AbstractArray{<:Number}, ::Nothing; kw...) = all(iszero, a)
_compare(::Nothing, b::AbstractArray{<:Number}; kw...) = all(iszero, b)
_compare(::Nothing, ::Nothing; kw...) = true
_compare(a::Number, b::Number; kw...) = isapprox(a, b; kw...)
_compare(a::Union{Tuple,NamedTuple}, b::Union{Tuple,NamedTuple}; kw...) =
    length(a) == length(b) && all(((x, y),) -> _compare(x, y; kw...), zip(values(a), values(b)))
_compare(a::NamedTuple, ::Nothing; kw...) = all(v -> _compare(v, nothing; kw...), values(a))
_compare(::Nothing, b::NamedTuple; kw...) = all(v -> _compare(nothing, v; kw...), values(b))
_compare(a::AbstractVector, b::AbstractVector; kw...) =
    length(a) == length(b) && all(((x, y),) -> _compare(x, y; kw...), zip(a, b))
_compare(a, b; kw...) = a == b

_f64(x::AbstractArray{<:AbstractFloat}) = Float64.(x)
_f64(x::Union{Tuple,NamedTuple}) = map(_f64, x)
_f64(x::AbstractVector{<:AbstractArray}) = map(_f64, x)
_f64(x) = x
_f32(x::AbstractArray{<:AbstractFloat}) = Float32.(x)
_f32(x::Union{Tuple,NamedTuple}) = map(_f32, x)
_f32(x::AbstractVector{<:AbstractArray}) = map(_f32, x)
_f32(x) = x

"""
    check_layer(model, x; mode=:train, backend=AutoTenferro(), steps=1, prepare, rtol, atol)

Compare loss, parameter gradients and returned states of Tenferro AD with Zygote, by
default in Float64. `x` is the model input; floating-point arrays are converted.
`prepare(ps, st, x)` returns the converted `(ps, st, x)` (default: all Float64). With
`steps > 1` the returned state is fed back (stateful layers).
"""
function check_layer(model, x; mode=:train, backend=AutoTenferro(), steps=1, seed=0,
                     rtol=1e-8, atol=1e-10, prepare=(ps, st, x) -> map(_f64, (ps, st, x)))
    rng = Xoshiro(seed)
    ps, st = Lux.setup(rng, model)
    ps, st, x = prepare(ps, st, x)
    mode === :test && (st = Lux.testmode(st))
    y, _ = model(x, ps, st)
    w = _weights(rng, y)
    st₁, st₂ = st, st
    ok = true
    for _ in 1:steps
        loss, g, st₁n, _ = withgradient(objective, model, ps, st₁, (x, w); backend)
        (lref, st₂n, _), back = Zygote.pullback(p -> objective(model, p, st₂, (x, w)), ps)
        gref = only(back((one(lref), nothing, nothing)))
        ok &= isapprox(loss, lref; rtol, atol)
        ok &= _compare(g, gref; rtol, atol)
        ok &= _compare(st₁n, st₂n; rtol, atol)
        st₁, st₂ = st₁n, st₂n
    end
    return ok
end
