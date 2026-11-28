# Lux/src/layers/normalize.jl. The layer bodies follow Lux and call the LuxLib.API
# methods for tensors (luxlib.jl). Running statistics stay plain arrays in `st`.
# WeightNorm works through `Lux.Utils.norm_except` below.

_eltype_convert(x, v) = convert(eltype(x), v)

function (BN::Lux.BatchNorm)(x::TensorType, ps, st::NamedTuple)
    if st.training isa Val{true}
        @assert size(x, ndims(x)) != 1 "Batch size for BatchNorm cannot be 1 during training"
    end
    σ = NNlib.fast_act(BN.activation, x)
    y, stats = API.batchnorm(
        x,
        Lux.safe_getproperty(ps, Val(:scale)),
        Lux.safe_getproperty(ps, Val(:bias)),
        Lux.safe_getproperty(st, Val(:running_mean)),
        Lux.safe_getproperty(st, Val(:running_var)),
        st.training,
        σ,
        _eltype_convert(x, BN.momentum),
        _eltype_convert(x, BN.epsilon),
    )
    return y, Lux.update_batchnorm_state(BN, st, stats)
end

function (GN::Lux.GroupNorm)(x::TensorType, ps, st::NamedTuple)
    σ = NNlib.fast_act(GN.activation, x)
    y = API.groupnorm(
        x,
        Lux.safe_getproperty(ps, Val(:scale)),
        Lux.safe_getproperty(ps, Val(:bias)),
        GN.groups,
        σ,
        _eltype_convert(x, GN.epsilon),
    )
    return y, st
end

function (IN::Lux.InstanceNorm)(x::TensorType, ps, st::NamedTuple)
    σ = NNlib.fast_act(IN.activation, x)
    y, stats = API.instancenorm(
        x,
        Lux.safe_getproperty(ps, Val(:scale)),
        Lux.safe_getproperty(ps, Val(:bias)),
        Lux.safe_getproperty(st, Val(:running_mean)),
        Lux.safe_getproperty(st, Val(:running_var)),
        st.training,
        σ,
        _eltype_convert(x, IN.momentum),
        _eltype_convert(x, IN.epsilon),
    )
    return y, Lux.update_instancenorm_state(IN, st, stats)
end

function (l::Lux.LayerNorm)(x::TensorType, ps, st::NamedTuple)
    σ = NNlib.fast_act(l.activation, x)
    y = API.layernorm(
        x,
        Lux.safe_getproperty(ps, Val(:scale)),
        Lux.safe_getproperty(ps, Val(:bias)),
        σ,
        l.dims,
        _eltype_convert(x, l.epsilon),
    )
    return y, st
end

function (rms::Lux.RMSNorm)(x::TensorType, ps, st::NamedTuple)
    ϵ = _eltype_convert(x, rms.epsilon)
    mean_sq = mean(abs2, x; dims=Tuple(1:length(rms.normalized_shape)))
    norm_x = x .* inv.(sqrt.(mean_sq .+ ϵ))
    Lux.has_affine(rms) && (norm_x = norm_x .* ps.scale)
    return norm_x, st
end

function Lux.Utils.norm_except(x::TensorType; dims::Union{Int,Tuple}=ndims(x))
    return sqrt.(sum(abs2, x; dims=Tuple(Lux.Utils.get_norm_except_dims(ndims(x), dims))))
end
