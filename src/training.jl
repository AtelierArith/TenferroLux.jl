# Gradients of Lux objectives with Tenferro's DifferentiationInterface backends.

const TenferroBackend = Union{AutoTenferro,AutoTenferroTraced}

_model_input(ref, data::Tuple) = isempty(data) ? data : (_tensorize(ref, first(data)), Base.tail(data)...)
_model_input(ref, data) = _tensorize(ref, data)

"""
    TenferroLux.withgradient(objective, model, ps, st, data; backend=AutoTenferro())

Evaluate `objective(model, ps, st, data) -> (loss, st, stats)` with Tenferro tensors and
return `(loss, grads, st, stats)`.

`ps` is differentiated directly as a (nested `NamedTuple`/`Tuple`) parameter tree;
`grads` has the same structure. `st` and `data` are passed as
`DifferentiationInterface.Constant`s. If `data` is a `Tuple`, its first element (the model
input) is converted to constant tensors of the differentiated context: floating-point
arrays (also inside tuples, named tuples and vectors of arrays) become tensors, other
values such as integer indices are passed unchanged. The remaining elements of `data`
(e.g. targets) are passed as they are. If `data` is not a `Tuple`, all of it is
converted in the same way.

Tensors in the returned `st` and `stats` are converted to `Array`s.
"""
function withgradient(objective::F, model, ps, st, data; backend::TenferroBackend=AutoTenferro()) where {F}
    aux = Ref{Any}(nothing)
    function f(p, st, data)
        ref = _first_tensor(p)
        ref === nothing && throw(ArgumentError("TenferroLux needs at least one floating-point parameter array to differentiate"))
        loss, stₙ, stats = objective(model, p, st, _model_input(ref, data))
        # Tensors of the gradient's context are closed when the gradient call returns.
        # A device state is copied into the matching CuArray before that close.
        st_out = try
            _materialize_like(stₙ, st)
        catch
            _materialize(stₙ)
        end
        aux[] = (st_out, _materialize(stats))
        return loss
    end
    loss, grads = DI.value_and_gradient(f, backend, ps, DI.Constant(st), DI.Constant(data))
    stₙ, stats = aux[]
    # Keep states on the device of the input states (running statistics under CUDA).
    stₙ = _like_state(st, stₙ)
    return loss, grads, stₙ, stats
end

# Materialize returned state tensors into the array type of the input states.
# `EagerTensor` + GPU destination goes device-to-device; everything else uses Array.
_materialize_like(x::EagerTensor, dest::AbstractGPUArray) =
    Tenferro.copy_to_device!(x, dest) ? dest : Array(x)
_materialize_like(x::TensorType, dest) = Array(x)
_materialize_like(x::Union{Tuple,NamedTuple}, dest::Union{Tuple,NamedTuple}) =
    map(_materialize_like, x, dest)
_materialize_like(x, dest) = _materialize(x)

# A state leaf in the array type of the corresponding input state leaf.
_like_state(x::AbstractArray, y::AbstractArray) =
    x isa Array || y isa typeof(x) ? y : copyto!(similar(x, eltype(y), size(y)), y)
_like_state(x::Tuple, y::Tuple) = map(_like_state, x, y)
_like_state(x::NamedTuple{K}, y::NamedTuple) where {K} = NamedTuple{K}(_like_state(Tuple(x), Tuple(y)))
_like_state(x, y) = y

function Lux.Training.compute_gradients_impl(
    backend::TenferroBackend, objective::F, data, ts::Lux.Training.TrainState
) where {F}
    loss, grads, st, stats = withgradient(objective, ts.model, ts.parameters, ts.states, data; backend)
    @set! ts.states = st
    return grads, loss, stats, ts
end
