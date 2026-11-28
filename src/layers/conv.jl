# Lux/src/layers/conv.jl layers whose Lux methods require `x::AbstractArray`.
# Pooling layers (incl. global/adaptive) and PixelShuffle are untyped in Lux and work
# unchanged through Tenferro's NNlib extension (`PoolDims`, `maxpool`, `meanpool`,
# `lpnormpool`, `pixel_shuffle` on tensors).

# Convolution dims from sizes only, so that the weight may be a tensor or a plain
# (frozen) array. `NNlib.DenseConvDims` accepts size tuples.
_conv_dims(x, w; kw...) = NNlib.DenseConvDims(size(x), size(w); kw...)

# `Lux.conv_transpose_dims` requires `AbstractArray`s but only uses their sizes; run it
# on uninitialized plain arrays of the same sizes.
_size_proxy(x::TensorType) = _proxy(x)
_size_proxy(x::AbstractArray) = x

# Lux's Conv body calls `LuxLib.API.fused_conv_bias_activation`, whose generic fallback
# uses `similar` + `conv!`; here `NNlib.conv` on tensors, then bias and activation.
function (c::Lux.Conv)(x::TensorType, ps, st::NamedTuple)
    W = ps.weight
    cdims = Lux.construct_crosscor_convdims(
        c.cross_correlation,
        _conv_dims(x, W; c.stride, padding=c.pad, c.dilation, c.groups),
    )
    σ = NNlib.fast_act(c.activation, x)
    y = NNlib.conv(x, W, cdims)
    return _act(σ, _add_bias(y, Lux.safe_getproperty(ps, Val(:bias)))), st
end

function (c::Lux.ConvTranspose)(x::TensorType, ps, st::NamedTuple)
    W = ps.weight
    cdims = Lux.construct_crosscor_convdims(
        c.cross_correlation,
        Lux.conv_transpose_dims(
            _size_proxy(x), _size_proxy(W); c.stride, padding=c.pad, c.dilation, c.groups, c.outpad
        ),
    )
    σ = NNlib.fast_act(c.activation, x)
    y = NNlib.∇conv_data(x, W, cdims)
    return _act(σ, _add_bias(y, Lux.safe_getproperty(ps, Val(:bias)))), st
end

function (m::Lux.Upsample)(x::TensorType, _, st::NamedTuple)
    return Lux.lux_upsample_scale_dispatch(m.upsample_mode, x, m.scale, m.align_corners), st
end
function (m::Lux.Upsample{Nothing})(x::TensorType, _, st::NamedTuple)
    return Lux.lux_upsample_size_dispatch(m.upsample_mode, x, m.size, m.align_corners), st
end
