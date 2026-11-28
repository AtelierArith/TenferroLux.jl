# Lux/src/layers/recurrent.jl. Cells accept tensor inputs with carries that are tensors
# or plain arrays (initial states, or carries stored in `st` by StatefulRecurrentCell).
# Recurrence slices tensors into vectors of tensors and then uses Lux's own methods;
# StatefulRecurrentCell and BidirectionalRNN are compositions and work unchanged.

# Initial carries: run Lux's code on a plain array of the input's size, which gives the
# same states (and RNG updates) as for plain arrays. Trainable states are tensors.
function Lux.init_recurrent_state(cell::Lux.AbstractRecurrentCell, x::TensorMatrix, ps, st::NamedTuple)
    return Lux.init_recurrent_state(cell, _proxy(x), ps, st)
end
function Lux.Utils.init_trainable_rnn_hidden_state(hidden_state::TensorVector, x::AbstractMatrix)
    return repeat(hidden_state, 1, size(x, 2))
end

_multigate(x, ::Val{N}) where {N} =
    ntuple(i -> x[((i - 1) * (size(x, 1) ÷ N) + 1):(i * (size(x, 1) ÷ N)), :], N)

# Unbatched (vector) inputs, as Lux's AbstractRecurrentCell fallbacks.
function (rnn::Lux.AbstractRecurrentCell)(x::TensorVector, ps, st::NamedTuple)
    (y, carry), stₙ = rnn(reshape(x, :, 1), ps, st)
    return (vec(y), map(vec, carry)), stₙ
end
function (rnn::Lux.AbstractRecurrentCell)((x, carry)::Tuple{TensorVector,Tuple}, ps, st::NamedTuple)
    (y, carry₂), stₙ = rnn((reshape(x, :, 1), map(c -> reshape(c, :, 1), carry)), ps, st)
    return (vec(y), map(vec, carry₂)), stₙ
end

for Cell in (:RNNCell, :LSTMCell, :GRUCell)
    @eval function (cell::Lux.$Cell)(x::TensorMatrix, ps, st::NamedTuple)
        carry, st = Lux.init_recurrent_state(cell, x, ps, st)
        return cell((x, carry), ps, st)
    end
end

function (rnn::Lux.RNNCell)((x, (h,))::Tuple{TensorMatrix,Tuple{Any}}, ps, st::NamedTuple)
    z₁ = _dense(ps.weight_hh, h, Lux.safe_getproperty(ps, Val(:bias_hh)))
    z₂ = _dense(ps.weight_ih, x, Lux.safe_getproperty(ps, Val(:bias_ih)))
    hₙ = _act(NNlib.fast_act(rnn.activation, x), z₁ .+ z₂)
    return (hₙ, (hₙ,)), st
end

function (lstm::Lux.LSTMCell)((x, (h, c))::Tuple{TensorMatrix,Tuple{Any,Any}}, ps, st::NamedTuple)
    z₁ = _dense(ps.weight_hh, h, Lux.safe_getproperty(ps, Val(:bias_hh)))
    z₂ = _dense(ps.weight_ih, x, Lux.safe_getproperty(ps, Val(:bias_ih)))
    input, forget, cell, output = _multigate(z₁ .+ z₂, Val(4))
    c₂ = NNlib.sigmoid_fast.(forget) .* c .+ NNlib.sigmoid_fast.(input) .* NNlib.tanh_fast.(cell)
    h₂ = NNlib.sigmoid_fast.(output) .* NNlib.tanh_fast.(c₂)
    return (h₂, (h₂, c₂)), st
end

function (gru::Lux.GRUCell)((x, (h,))::Tuple{TensorMatrix,Tuple{Any}}, ps, st::NamedTuple)
    z₁ = _dense(ps.weight_ih, x, Lux.safe_getproperty(ps, Val(:bias_ih)))
    z₂ = _dense(ps.weight_hh, h, Lux.safe_getproperty(ps, Val(:bias_hh)))
    gxs₁, gxs₂, gxs₃ = _multigate(z₁, Val(3))
    ghbs₁, ghbs₂, ghbs₃ = _multigate(z₂, Val(3))
    r = NNlib.sigmoid_fast.(gxs₁ .+ ghbs₁)
    z = NNlib.sigmoid_fast.(gxs₂ .+ ghbs₂)
    n = NNlib.tanh_fast.(gxs₃ .+ r .* ghbs₃)
    h′ = (one(eltype(z)) .- z) .* n .+ z .* h
    return (h′, (h′,)), st
end

_time_slices(x, ordering) = (d = _time_dimension(x, ordering); [selectdim(x, d, i) for i in 1:size(x, d)])

function (r::Lux.Recurrence)(x::TensorType, ps, st::NamedTuple)
    return LuxCore.apply(r, _time_slices(x, r.ordering), ps, st)
end
