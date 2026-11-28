# Losses on Tenferro tensors.

"""
    logitcrossentropy(ŷ, y)

Mean softmax cross-entropy over the last dimension. `ŷ` are logits
(`nclasses × batch`), `y` a one-hot (or probability) matrix of the same shape.
Equivalent to `Lux.CrossEntropyLoss(; logits=Val(true))`.
"""
function logitcrossentropy(ŷ::TensorType, y)
    T = eltype(ŷ)
    y′ = y isa AbstractArray ? convert(AbstractArray{T}, y) : y
    return -sum(y′ .* NNlib.logsoftmax(ŷ; dims=1)) / T(size(y, ndims(y)))
end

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

LFI.fused_agg(::typeof(sum), op::OP, x::TensorType) where {OP} = sum(op.(x))
for Agg in (typeof(sum), typeof(mean))
    @eval begin
        LFI.fused_agg(f::$Agg, op::OP, x::TensorType, y::TensorOrArray) where {OP} = f(_loss_op(op, x, y))
        LFI.fused_agg(f::$Agg, op::OP, x::AbstractArray, y::TensorType) where {OP} = f(_loss_op(op, x, y))
    end
end
LFI.fused_agg(::Nothing, op::OP, x::TensorType, y::TensorOrArray) where {OP} = _loss_op(op, x, y)
