# LuxLib.API functions for Tenferro tensors. LuxLib restricts these to `AbstractArray`
# and dispatches to fused/looped kernels; here they are composed from differentiable
# Tenferro operations with LuxLib's semantics (and LuxLib's random number draws).

const API = LuxLib.API
const Impl = LuxLib.Impl

# --- dense / bias / activation ----------------------------------------------------

_bias_shape(x, b) = ndims(x) == 1 ? (length(b),) : ntuple(i -> i == ndims(x) - 1 ? length(b) : 1, ndims(x))
_add_bias(x, ::Nothing) = x
_add_bias(x, b) = x .+ reshape(b, _bias_shape(x, b))

"`W * x .+ b` for a weight matrix and a vector or matrix input, either of which may be a tensor."
_dense(W, x, b) = Tenferro.dense(identity, W, x, b)

const _OptVector = Union{Nothing,TensorVector,AbstractVector}

# One native kernel (and native derivatives) for `identity` and `relu`; Tenferro composes
# the other activations.
API.fused_dense_bias_activation(σ::F, W::TensorMatrix, x::Union{TensorMatrix,AbstractMatrix}, b::_OptVector) where {F} =
    Tenferro.dense(σ, W, x, b)
API.fused_dense_bias_activation(σ::F, W::AbstractMatrix, x::TensorMatrix, b::_OptVector) where {F} =
    Tenferro.dense(σ, W, x, b)

API.bias_activation(σ::F, x::TensorType, b::_OptVector) where {F} = _act(σ, _add_bias(x, b))
API.bias_activation!!(σ::F, x::TensorType, b::_OptVector) where {F} = _act(σ, _add_bias(x, b))
API.fast_activation(σ::F, x::TensorType) where {F} = _act(σ, x)
API.fast_activation!!(σ::F, x::TensorType) where {F} = _act(σ, x)

API.batched_matmul(x::TensorType, y::TensorOrArray) = NNlib.batched_mul(x, y)
API.batched_matmul(x::AbstractArray, y::TensorType) = NNlib.batched_mul(x, y)

# --- dropout ------------------------------------------------------------------------

function _dropout_mask(rng, x, p, invp, dims)
    # Same mask (and RNG update) as LuxLib draws for a plain array of this size.
    return Impl.generate_dropout_mask(rng, _proxy(x), p, invp, dims)
end

function API.dropout(rng::AbstractRNG, x::TensorType, p::T, training, invp::T, dims) where {T}
    _istraining(training) || return (x, x, rng)
    mask, rngₙ = _dropout_mask(rng, x, p, invp, dims)
    return x .* mask, mask, rngₙ
end

function API.dropout(
    rng::AbstractRNG, x::TensorType, mask, p::T, training, update_mask, invp::T, dims
) where {T}
    _istraining(update_mask) && return API.dropout(rng, x, p, training, invp, dims)
    _istraining(training) || return (x, mask, rng)
    Impl.check_dropout_mask_shape_mismatch(_proxy(x), mask, dims)
    return x .* mask, mask, rng
end

function API.alpha_dropout(rng::AbstractRNG, x::TensorType, p, training)
    T = eltype(x)
    α = T(-1.7580993408473766)
    A = T(inv(sqrt((1 - p) * (1 + p * α^2))))
    B = T(-A * α * p)
    return API.alpha_dropout(rng, x, p, training, α, A, B)
end

function API.alpha_dropout(rng::AbstractRNG, x::TensorType, p, training, α, A, B)
    _istraining(training) || return (x, rng)
    T = eltype(x)
    noise, rngₙ = Impl.generate_alpha_dropout_noise(rng, _proxy(x))
    keep = noise .> p
    return ifelse.(keep, x, T(α)) .* T(A) .+ T(B), rngₙ
end

# --- normalization ------------------------------------------------------------------

_default_epsilon(x) = (T = real(eltype(x)); T(eps(T)^(5 / 7)))

function _mean_var(x, dims)
    μ = mean(x; dims)
    return μ, var(x; dims, corrected=false, mean=μ)
end

_reshape_or_nothing(::Nothing, _) = nothing
_reshape_or_nothing(x, shape) = reshape(x, shape)

# LuxLib.Impl.affine_normalize
function _affine_normalize(act::F, x, μ, σ², ::Nothing, ::Nothing, ϵ) where {F}
    γ′ = inv.(sqrt.(σ² .+ ϵ))
    β′ = zero(eltype(x)) .- μ .* γ′
    return _act(act, x .* γ′ .+ β′)
end
function _affine_normalize(act::F, x, μ, σ², γ, β, ϵ) where {F}
    γ′ = γ ./ sqrt.(σ² .+ ϵ)
    β′ = β .- μ .* γ′
    return _act(act, x .* γ′ .+ β′)
end

# Statistics for batch/instance normalization: `reduce_dims` of `x` are normalized;
# running statistics (plain vectors or `nothing`) are used in test mode and updated
# (as plain arrays, without derivatives) in training mode, as in LuxLib.
# Running statistics may live on the GPU; the update is carried out on the host and
# `_like_state` in training.jl moves the result back to the state's array type.
_host_copy(x::Array) = x
_host_copy(x::AbstractArray) = Array(x)

function _batch_statistics(x, rμ, rσ², reduce_dims, training::Bool, momentum)
    N = ndims(x)
    shape = ntuple(i -> i == N - 1 ? size(x, N - 1) : 1, N)
    if rμ === nothing || rσ² === nothing
        μ, σ² = _mean_var(x, reduce_dims)
        return (μ, σ²), (nothing, nothing)
    elseif !training
        return (reshape(_host_copy(rμ), shape), reshape(_host_copy(rσ²), shape)), (rμ, rσ²)
    end
    μ, σ² = _mean_var(x, reduce_dims)
    μₐ, σ²ₐ = _value_array(μ), _value_array(σ²)
    if last(reduce_dims) != N
        μₐ, σ²ₐ = mean(μₐ; dims=N), mean(σ²ₐ; dims=N)
    end
    T = eltype(x)
    m = T(prod(d -> size(x, d), reduce_dims))
    m₁ = momentum
    m₂ = momentum * m / (m - one(m))
    rμₙ = (1 - m₁) .* _host_copy(rμ) .+ m₁ .* vec(μₐ)
    rσ²ₙ = (1 - m₁) .* _host_copy(rσ²) .+ m₂ .* vec(σ²ₐ)
    return (μ, σ²), (rμₙ, rσ²ₙ)
end

function _normalization(x, rμ, rσ², γ, β, reduce_dims, training, momentum, ϵ, act::F) where {F}
    N = ndims(x)
    shape = ntuple(i -> i == N - 1 ? size(x, N - 1) : 1, N)
    (μ, σ²), (rμₙ, rσ²ₙ) = _batch_statistics(x, rμ, rσ², reduce_dims, _istraining(training), momentum)
    y = _affine_normalize(act, x, μ, σ², _reshape_or_nothing(γ, shape), _reshape_or_nothing(β, shape), ϵ)
    return y, rμₙ, rσ²ₙ
end

function API.batchnorm(
    x::TensorType, γ, β, rμ, rσ², training, act::F=identity, momentum=0.1f0,
    epsilon=_default_epsilon(x),
) where {F}
    N = ndims(x)
    y, rμₙ, rσ²ₙ = _normalization(x, rμ, rσ², γ, β, (ntuple(identity, N - 2)..., N), training, momentum, epsilon, act)
    return y, (; running_mean=rμₙ, running_var=rσ²ₙ)
end

function API.instancenorm(
    x::TensorType, γ, β, rμ::_OptVector, rσ²::_OptVector, training, act::F=identity, momentum=0.1f0,
    epsilon=_default_epsilon(x),
) where {F}
    y, rμₙ, rσ²ₙ = _normalization(x, rμ, rσ², γ, β, ntuple(identity, ndims(x) - 2), training, momentum, epsilon, act)
    return y, (; running_mean=rμₙ, running_var=rσ²ₙ)
end
function API.instancenorm(x::TensorType, γ, β, training::Union{Val,Static.StaticBool}, act::F=identity, epsilon=_default_epsilon(x)) where {F}
    return first(API.instancenorm(x, γ, β, nothing, nothing, training, act, nothing, epsilon))
end

function API.groupnorm(x::TensorType, γ, β, groups::Int, act::F=identity, epsilon=_default_epsilon(x)) where {F}
    N = ndims(x)
    sx = size(x)
    x′ = reshape(x, sx[1:(N - 2)]..., sx[N - 1] ÷ groups, groups, sx[N])
    μ, σ² = _mean_var(x′, ntuple(identity, N - 1))
    shape = ntuple(i -> i == N - 1 ? sx[N - 1] ÷ groups : (i == N ? groups : 1), N + 1)
    y = _affine_normalize(act, x′, μ, σ², _reshape_or_nothing(γ, shape), _reshape_or_nothing(β, shape), epsilon)
    return reshape(y, sx)
end

_layernorm_dims(x, ::Nothing, ::Nothing, ::Nothing) =
    throw(ArgumentError("`dims` must be passed explicitly if `scale` and `bias` are `nothing`"))
_layernorm_dims(x, γ, β, ::Nothing) = ntuple(identity, ndims(x) - ndims(γ))
_layernorm_dims(x, γ, β, ::Colon) = ntuple(identity, ndims(x))
_layernorm_dims(x, γ, β, dims) = Tuple(dims)

_expand_layernorm(x, ::Nothing) = nothing
function _expand_layernorm(x, γ)
    N, M = ndims(x), ndims(γ)
    N == M && return γ
    N > M && return reshape(γ, size(γ)..., ntuple(Returns(1), N - M)...)
    all(==(1), size(γ)[(N + 1):M]) ||
        throw(DimensionMismatch("cannot reshape scale/bias of size $(size(γ)) to ndims $N"))
    return reshape(γ, ntuple(i -> size(γ, i), N))
end

function API.layernorm(x::TensorType, γ, β, act::F=identity, dims=1:(ndims(x) - 1), epsilon=_default_epsilon(x)) where {F}
    μ, σ² = _mean_var(x, _layernorm_dims(x, γ, β, dims))
    return _affine_normalize(act, x, μ, σ², _expand_layernorm(x, γ), _expand_layernorm(x, β), epsilon)
end

# --- attention ----------------------------------------------------------------------

# Bool mask (kv_len × q_len) of NNlib's causal masks.
function _causal_mask(q_len, kv_len, is_causal)
    shift = is_causal === :bottom_right ? kv_len - q_len : 0
    return [j <= i + shift for j in 1:kv_len, i in 1:q_len]
end

_and_mask(::Nothing, ::Nothing) = nothing
_and_mask(a, ::Nothing) = a
_and_mask(::Nothing, b) = b
_and_mask(a, b) = a .& b

function API.scaled_dot_product_attention(
    q::TensorType, k::TensorOrArray, v::TensorOrArray; head_dim::Int=1, token_dim::Int=3,
    scale=nothing, mask=nothing, is_causal::Union{Bool,Nothing}=nothing, bias=nothing,
    fdrop::F=identity, return_attention_weights::Bool=true,
) where {F}
    N = ndims(q)
    @assert N ≥ 4 "N must be at least 4"
    @assert ndims(k) == N && ndims(v) == N
    @assert head_dim ≠ token_dim && 1 ≤ head_dim ≤ 3 && 1 ≤ token_dim ≤ 3
    k, v = _constant(q, k), _constant(q, v)
    T = eltype(q)
    heads_dim = only(setdiff(1:3, (head_dim, token_dim)))
    perm = (head_dim, heads_dim, token_dim, 4:N...)
    if perm != ntuple(identity, N)
        q, k, v = permutedims(q, perm), permutedims(k, perm), permutedims(v, perm)
    end
    if is_causal isa Bool
        @assert mask === nothing "`mask` and `is_causal` cannot both be specified"
    end
    # One batch dimension, as NNlib's attention does internally.
    batch = size(q)[4:end]
    q, k, v = map(a -> reshape(a, size(a, 1), size(a, 2), size(a, 3), :), (q, k, v))
    d, nheads, q_len = size(q, 1), size(q, 2), size(q, 3)
    kv_len = size(k, 3)
    causal = if is_causal === true
        q_len == 1 ? false : (q_len < kv_len ? :bottom_right : true)
    else
        false
    end
    causal === false || (mask = _and_mask(mask, _causal_mask(q_len, kv_len, causal)))
    r = nheads ÷ size(k, 2)
    if r > 1  # grouped-query attention: repeat each key/value head `r` times
        idx = [(h - 1) ÷ r + 1 for h in 1:nheads]
        k, v = k[:, idx, :, :], v[:, idx, :, :]
    end
    s = scale === nothing ? inv(sqrt(T(d))) : inv(T(scale))
    kt = permutedims(k, (3, 1, 2, 4))              # kv_len × d × heads × batch
    qt = permutedims(q, (1, 3, 2, 4)) .* s         # d × q_len × heads × batch
    logits = NNlib.batched_mul(kt, qt)             # kv_len × q_len × heads × batch
    bias === nothing || (logits = logits .+ bias)
    mask === nothing || (logits = ifelse.(mask, logits, typemin(T)))
    α = fdrop(NNlib.softmax(logits; dims=1))
    vt = permutedims(v, (1, 3, 2, 4))              # dv × kv_len × heads × batch
    x = permutedims(NNlib.batched_mul(vt, α), (1, 3, 2, 4))  # dv × heads × q_len × batch
    x = reshape(x, size(x, 1), size(x, 2), size(x, 3), batch...)
    return_attention_weights || return x, nothing
    return x, reshape(α, size(α, 1), size(α, 2), size(α, 3), batch...)
end
