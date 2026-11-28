# Lux/src/layers/embedding.jl. Integer inputs (a number, a vector/array of indices,
# a tuple of integers or of index arrays) use Lux's own methods: they index the weight
# tensor or call Tenferro's `NNlib.gather`.
# MultiHeadAttention (attention.jl) is generic and uses the LuxLib attention method.

const _TensorWeight = NamedTuple{(:weight,),<:Tuple{TensorType}}

# One-hot inputs (`Bool` arrays with `in_dims` rows, e.g. OneHotArrays): `weight * x`.
# Lux itself does not accept one-hot arrays in `Embedding`.
(e::Lux.Embedding)(x::AbstractVector{Bool}, ps::_TensorWeight, st::NamedTuple) = _onehot_embedding(x, ps, st)
(e::Lux.Embedding)(x::AbstractArray{Bool}, ps::_TensorWeight, st::NamedTuple) = _onehot_embedding(x, ps, st)
function _onehot_embedding(x, ps, st)
    W = ps.weight
    size(x, 1) == size(W, 2) ||
        throw(DimensionMismatch("one-hot input must have $(size(W, 2)) rows, got $(size(x, 1))"))
    y = W * convert(Matrix{eltype(W)}, reshape(x, size(x, 1), :))
    ndims(x) == 1 && return vec(y), st
    return reshape(y, size(y, 1), size(x)[2:end]...), st
end

function (spe::Lux.SinusoidalPositionalEmbedding)(x::TensorType, ps, st::NamedTuple)
    y = reshape(x, 1, size(x)...) .* st.sigmas
    return vcat(sin.(y), cos.(y)) .* spe.scale, st
end

function (rope::Lux.RotaryPositionalEmbedding)(x::Tensor4, ps, st::NamedTuple)
    return Lux.apply_rotary_embedding(x, st.cos_cache, st.sin_cache; seq_dim=3), st
end

function Lux.apply_rotary_embedding(x::Tensor4, cos_cache::AbstractMatrix, sin_cache::AbstractMatrix; seq_dim::Integer, kwargs...)
    @assert 1 ≤ seq_dim ≤ 4 "seq_dim must be between 1 and 4"
    return Lux.apply_rotary_embedding(x, 1:size(x, seq_dim), cos_cache, sin_cache; seq_dim, kwargs...)
end

function Lux.apply_rotary_embedding(
    x::Tensor4, input_positions::AbstractVector{<:Integer}, cos_cache::AbstractMatrix,
    sin_cache::AbstractMatrix; seq_dim::Integer,
)
    @assert seq_dim != 1 "seq_dim cannot be the first dimension"
    @assert 1 ≤ seq_dim ≤ 4 "seq_dim must be between 1 and 4"
    @assert size(cos_cache) == size(sin_cache)
    h_d, seq_len = size(x, 1), size(x, seq_dim)
    h_d_2 = h_d ÷ 2
    c_1, c_2 = size(cos_cache)
    low_memory_variant = if c_1 == h_d
        false
    elseif c_1 == h_d_2
        true
    else
        throw(DimensionMismatch("Input Dimension Mismatch: Expected $(h_d) or $(h_d_2), got $(c_1)"))
    end
    @assert seq_len ≤ c_2 "Sequence length ($seq_len) must be less than $(c_2)"
    @assert seq_len == length(input_positions)
    T = eltype(x)
    # The caches are plain arrays; convert them to the input's element type.
    cosc, sinc = Lux.standardize_cache_size(
        T.(cos_cache[:, input_positions]), T.(sin_cache[:, input_positions]), seq_dim
    )
    x1 = x[1:h_d_2, :, :, :]
    x2 = x[(h_d_2 + 1):h_d, :, :, :]
    if low_memory_variant
        first_half = x1 .* cosc .- x2 .* sinc
        second_half = x2 .* cosc .+ x1 .* sinc
        return vcat(first_half, second_half)
    end
    x_rotated = vcat(zero(T) .- x2, x1)
    return x .* cosc .+ x_rotated .* sinc
end
