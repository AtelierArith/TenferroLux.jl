# Tensor type aliases and small helpers shared by the layer methods.

"Eager or traced Tenferro tensor (differentiable or constant)."
const TensorType = Union{EagerTensor,TracedTensor}
const TensorVector = Union{EagerTensor{<:Any,1},TracedTensor{<:Any,1}}
const TensorMatrix = Union{EagerTensor{<:Any,2},TracedTensor{<:Any,2}}
const Tensor4 = Union{EagerTensor{<:Any,4},TracedTensor{<:Any,4}}
const TensorOrArray = Union{TensorType,AbstractArray}

# Tensors are Functors leaves through Tenferro's Functors extension (Functors is loaded
# by Lux); Lux's `recursive_eltype` needs its own method.
Lux.recursive_eltype(x::TensorType, ::Static.StaticBool) = eltype(x)

"Element types of differentiable tensors."
const ADElement = Union{Float32,Float64,ComplexF32,ComplexF64}

# A constant tensor in the context of `ref` (tensors pass through).
_constant(ref::TensorType, x::AbstractArray) = Tenferro.constant(ref, x)
_constant(::TensorType, x::TensorType) = x

# Uninitialized plain array with the size and element type of `x`. Lux/LuxLib helpers
# that only use `similar`/`size` of their input (dropout masks, RNN initial states)
# run on it, so that random numbers are drawn exactly as for plain arrays.
_proxy(x::TensorType) = Array{eltype(x)}(undef, size(x))

_act(::typeof(identity), x) = x
_act(σ::F, x) where {F} = σ.(x)

_static_known(x) = Static.known(x)

"`true`/`false` for the training flags used by Lux/LuxLib."
_istraining(::Val{T}) where {T} = T
_istraining(t::Static.StaticBool) = Static.known(t)
# LuxLib's `nothing` means "training if inside an AD call"; Tenferro tensors only
# appear in a Tenferro AD call (or a user-built tensor graph), so treat it as training.
_istraining(::Nothing) = true

# Find a tensor in a nested parameter structure.
_first_tensor(x::TensorType) = x
function _first_tensor(x::Union{Tuple,NamedTuple})
    for v in values(x)
        t = _first_tensor(v)
        t === nothing || return t
    end
    return nothing
end
_first_tensor(x) = nothing

# Floating-point arrays of the model input become constant tensors; everything else
# (integer indices, Bool masks, numbers, ...) is passed unchanged.
_tensorize(ref, x::AbstractArray{<:ADElement}) = _constant(ref, x)
_tensorize(ref, x::AbstractArray{<:AbstractArray{<:ADElement}}) =
    map(v -> _tensorize(ref, v), x)
_tensorize(ref, x::Union{Tuple,NamedTuple}) = map(v -> _tensorize(ref, v), x)
_tensorize(ref, x) = x

# Tensors in states/statistics returned from the objective become plain arrays.
_materialize(x::TensorType) = Array(x)
_materialize(x::Tenferro.EagerScalar) = x[]
_materialize(x::Union{Tuple,NamedTuple}) = map(_materialize, x)
_materialize(x::AbstractArray{<:Union{TensorType,Tenferro.EagerScalar}}) = map(_materialize, x)
_materialize(x) = x

# Plain array of a tensor's value (running statistics); `Array` does not record AD.
_value_array(x::TensorType) = Array(x)
_value_array(x::AbstractArray) = x
_value_array(::Nothing) = nothing
