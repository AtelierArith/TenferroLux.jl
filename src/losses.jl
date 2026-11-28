# Losses on Tenferro tensors.

"""
    logitcrossentropy(ŷ, y)

Mean softmax cross-entropy with classes along the first dimension, averaged over all
other entries (columns). `ŷ` are `Float32` or `Float64` logits (`nclasses × batch...`),
`y` one-hot (or probability) targets of the same shape. Equivalent to
`Lux.CrossEntropyLoss(; logits=Val(true))`; computed by `Tenferro.logitcrossentropy`.
"""
logitcrossentropy(ŷ::TensorType, y) = Tenferro.logitcrossentropy(ŷ, y; agg=mean)

"""
    mse(ŷ, y)

Mean squared error. Equivalent to `Lux.MSELoss()`.
"""
function mse(ŷ::TensorType, y)
    T = eltype(ŷ)
    y′ = y isa AbstractArray ? convert(AbstractArray{T}, y) : y
    return sum(abs2.(ŷ .- y′)) / T(length(ŷ))
end

# Lux's loss functions aggregate with `sum(op, x)` or broadcast scalar loss functions;
# lower the ones that have a Tenferro composition. This makes `CrossEntropyLoss(;
# logits=Val(true))`, `MSELoss`, `MAELoss` (and their `agg` variants) work on tensors.
const LFI = Lux.LossFunctionImpl

_loss_op(::typeof(LFI.l2_distance_loss), x, y) = abs2.(x .- y)
_loss_op(::typeof(LFI.l1_distance_loss), x, y) = abs.(x .- y)
_loss_op(op::F, x, y) where {F} = op.(x, y)

# `CrossEntropyLoss(; logits=Val(true))` with classes along the first dimension and `mean`
# or `sum` aggregation is one native Tenferro kernel.
function Lux.compute_cross_entropy(::Val{true}, loss::Lux.CrossEntropyLoss, ŷ::TensorType, ỹ, ϵ)
    if loss.dims == 1 && (loss.agg === mean || loss.agg === sum) && eltype(ŷ) <: Union{Float32,Float64} &&
       (!(ỹ isa TensorType) || eltype(ỹ) === eltype(ŷ))
        return Tenferro.logitcrossentropy(ŷ, ỹ; agg=loss.agg)
    end
    return LFI.fused_agg(loss.agg, -, sum(ỹ .* NNlib.logsoftmax(ŷ; dims=loss.dims); dims=loss.dims))
end

LFI.fused_agg(::typeof(sum), op::OP, x::TensorType) where {OP} = sum(op.(x))
for Agg in (typeof(sum), typeof(mean))
    @eval begin
        LFI.fused_agg(f::$Agg, op::OP, x::TensorType, y::TensorOrArray) where {OP} = f(_loss_op(op, x, y))
        LFI.fused_agg(f::$Agg, op::OP, x::AbstractArray, y::TensorType) where {OP} = f(_loss_op(op, x, y))
    end
end
LFI.fused_agg(::Nothing, op::OP, x::TensorType, y::TensorOrArray) where {OP} = _loss_op(op, x, y)
