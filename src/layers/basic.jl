# Lux/src/layers/basic.jl layers whose Lux methods require `x::AbstractArray`.
# NoOpLayer and WrappedFunction accept any input and work unchanged, as do the
# containers in Lux/src/layers/containers.jl (Chain, Parallel, SkipConnection,
# BranchLayer, PairwiseFusion, Maxout, RepeatedLayer).

function (r::Lux.ReshapeLayer)(x::TensorType, _, st::NamedTuple)
    return reshape(x, r.dims..., size(x, ndims(x))), st
end

_time_dimension(x, ::Lux.TimeLastIndex) = ndims(x)
_time_dimension(x, ::Lux.BatchLastIndex) = ndims(x) ≤ 2 ? ndims(x) : ndims(x) - 1

function (r::Lux.ReverseSequence{Nothing})(x::TensorType, _, st::NamedTuple)
    return reverse(x; dims=max(ndims(x) - 1, 1)), st
end
function (r::Lux.ReverseSequence{<:Lux.AbstractTimeSeriesDataBatchOrdering})(x::TensorType, _, st::NamedTuple)
    return reverse(x; dims=_time_dimension(x, r.dim)), st
end
function (r::Lux.ReverseSequence{Static.StaticInt{N}})(x::TensorType, _, st::NamedTuple) where {N}
    ndims(x) == 1 && N != 1 &&
        throw(ArgumentError("Cannot specify a dimension ($(N) != 1) for AbstractVector"))
    return reverse(x; dims=N), st
end

function (::Lux.FlattenLayer{Nothing})(x::TensorType, _, st::NamedTuple)
    return reshape(x, :, size(x, ndims(x))), st
end
function (f::Lux.FlattenLayer)(x::TensorType, _, st::NamedTuple)
    n = _static_known(f.N)
    @assert n < ndims(x)
    return reshape(x, :, size(x)[(n + 1):end]...), st
end

_index(i::Static.StaticInt) = Static.known(i)
_index(i) = i
(s::Lux.SelectDim)(x::TensorType, _, st::NamedTuple) = selectdim(x, _index(s.dim), _index(s.index)), st

# Dense on vectors, matrices and higher-rank inputs (features along dimension 1).
# `Tenferro.dense` runs identity and relu layers as one native kernel.
function _apply_dense(σ::F, W, x, b) where {F}
    ndims(x) <= 2 && return Tenferro.dense(σ, W, x, b)
    y = Tenferro.dense(σ, W, reshape(x, size(x, 1), :), b)
    return reshape(y, size(y, 1), size(x)[2:end]...)
end

function (d::Lux.Dense)(x::TensorType, ps, st::NamedTuple)
    σ = NNlib.fast_act(d.activation, x)
    return _apply_dense(σ, ps.weight, x, Lux.safe_getproperty(ps, Val(:bias))), st
end

function (d::Lux.Scale)(x::TensorType, ps, st::NamedTuple)
    σ = NNlib.fast_act(d.activation, x)
    y = x .* ps.weight
    bias = Lux.safe_getproperty(ps, Val(:bias))
    bias === nothing || (y = y .+ bias)
    return _act(σ, y), st
end

function (b::Lux.Bilinear)((x, y)::Tuple{TensorOrArray,TensorOrArray}, ps, st::NamedTuple)
    W = ps.weight
    x, y = _constant(W, x), _constant(W, y)
    @assert size(x)[2:end] == size(y)[2:end]
    s₁, s₂, s₃ = size(W)
    x′, y′ = reshape(x, s₂, :), reshape(y, s₃, :)
    Wy = reshape(reshape(W, :, s₃) * y′, s₁, s₂, :)
    Wyx = reshape(NNlib.batched_mul(Wy, reshape(x′, s₂, 1, :)), s₁, :)
    σ = NNlib.fast_act(b.activation, Wyx)
    z = _act(σ, _add_bias(Wyx, Lux.safe_getproperty(ps, Val(:bias))))
    ndims(x) ≤ 2 && return z, st
    return reshape(z, s₁, size(x)[2:end]...), st
end
(b::Lux.Bilinear)(x::TensorType, ps, st::NamedTuple) = b((x, x), ps, st)

# Run the wrapped layer with the input and the floating-point parameters cast to `T`,
# and cast the output back to the input's element type; the casts are differentiable.
# (Lux's plain-array method casts only the input.)
function (model::Lux.AlternatePrecision{T})(x::TensorType, ps, st::NamedTuple) where {T}
    y, stₙ = model.layer(_cast(T, x), _cast(T, ps), st)
    return _cast(eltype(x), y), stₙ
end

_cast(::Type{T}, x::TensorType) where {T} = eltype(x) === T ? x : T.(x)
_cast(::Type{T}, x::AbstractArray{<:AbstractFloat}) where {T} = eltype(x) === T ? x : T.(x)
_cast(::Type{T}, x::Union{Tuple,NamedTuple}) where {T} = map(v -> _cast(T, v), x)
_cast(::Type, x) = x
