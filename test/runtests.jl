using Test
using Lux, Random, Zygote, Optimisers
using TenferroLux
using TenferroLux: withgradient

include("harness.jl")

# ---------------------------------------------------------------------------------------
# Lux layer coverage. Every layer type exported by Lux (and Lux.Experimental) must appear
# here; `:supported` layers have test cases below (forward + gradient vs Zygote).
# ---------------------------------------------------------------------------------------
const COVERAGE = Dict(
    # basic.jl
    :Dense => :supported, :Scale => :supported, :Bilinear => :supported,
    :ReshapeLayer => :supported, :FlattenLayer => :supported, :SelectDim => :supported,
    :NoOpLayer => :supported, :WrappedFunction => :supported, :ReverseSequence => :supported,
    :AlternatePrecision => :supported,
    # containers.jl
    :Chain => :supported, :Parallel => :supported, :SkipConnection => :supported,
    :BranchLayer => :supported, :PairwiseFusion => :supported, :Maxout => :supported,
    :RepeatedLayer => :supported,
    # dropout.jl
    :Dropout => :supported, :AlphaDropout => :supported, :VariationalHiddenDropout => :supported,
    # normalize.jl
    :BatchNorm => :supported, :GroupNorm => :supported, :InstanceNorm => :supported,
    :LayerNorm => :supported, :RMSNorm => :supported, :WeightNorm => :supported,
    # recurrent.jl
    :RNNCell => :supported, :LSTMCell => :supported, :GRUCell => :supported,
    :Recurrence => :supported, :StatefulRecurrentCell => :supported, :BidirectionalRNN => :supported,
    # attention.jl / embedding.jl
    :MultiHeadAttention => :supported, :Embedding => :supported,
    :SinusoidalPositionalEmbedding => :supported, :RotaryPositionalEmbedding => :supported,
    # conv.jl / pooling.jl
    :Conv => :supported, :ConvTranspose => :supported, :Upsample => :supported, :PixelShuffle => :supported,
    :MaxPool => :supported, :MeanPool => :supported, :LPPool => :supported,
    :GlobalMaxPool => :supported, :GlobalMeanPool => :supported, :GlobalLPPool => :supported,
    :AdaptiveMaxPool => :supported, :AdaptiveMeanPool => :supported, :AdaptiveLPPool => :supported,
    # extension.jl: wrap other frameworks' arrays/AD
    :FluxLayer => :not_applicable, :SimpleChainsLayer => :not_applicable,
    # helpers / contrib
    :CompactLuxLayer => :supported, :DebugLayer => :supported, :FrozenLayer => :supported,
)

_layer_names(mod) = [n for n in names(mod) if (v = getfield(mod, n); v isa Type && v <: Lux.AbstractLuxLayer &&
                         !isabstracttype(v))]

r = Xoshiro(1)
cell_carry(cell, B) = Tuple(randn(r, 4, B) for _ in 1:(cell isa LSTMCell ? 2 : 1))
const CELLS = (
    RNNCell(3 => 4), LSTMCell(3 => 4), GRUCell(3 => 4),
    RNNCell(3 => 4, relu; train_state=true, init_state=Lux.glorot_uniform),
    LSTMCell(3 => 4; train_state=true, train_memory=true),
    GRUCell(3 => 4; train_state=true, use_bias=false),
)

# (layer name, model, input, keyword arguments of check_layer)
CASES = Any[
    (:Chain, Chain(Dense(4 => 5, relu), Dense(5 => 3)), randn(r, 4, 6), (;)),
    (:Dense, Dense(4 => 5, relu), randn(r, 4, 6), (;)),
    (:Dense, Dense(4 => 5, gelu), randn(r, 4, 2, 3), (;)),
    (:Dense, Dense(4 => 5, tanh; use_bias=false), randn(r, 4), (;)),
    (:Scale, Chain(Dense(4 => 4), Scale(4, sigmoid)), randn(r, 4, 3), (;)),
    (:Scale, Chain(Dense(4 => 4), Scale(4; use_bias=false)), randn(r, 4, 3), (;)),
    (:Bilinear, Bilinear((4, 3) => 2, tanh), (randn(r, 4, 5), randn(r, 3, 5)), (;)),
    (:Bilinear, Bilinear(4 => 2), randn(r, 4, 5), (;)),
    (:Bilinear, Bilinear((4, 3) => 2), (randn(r, 4, 2, 5), randn(r, 3, 2, 5)), (;)),
    (:ReshapeLayer, Chain(Dense(4 => 6), ReshapeLayer((2, 3))), randn(r, 4, 5), (;)),
    (:FlattenLayer, Chain(Dense(4 => 6), ReshapeLayer((2, 3)), FlattenLayer()), randn(r, 4, 5), (;)),
    (:FlattenLayer, Chain(Dense(4 => 6), ReshapeLayer((2, 3)), FlattenLayer(; N=1)), randn(r, 4, 5), (;)),
    (:SelectDim, Chain(Dense(4 => 6), ReshapeLayer((2, 3)), SelectDim(2, 2)), randn(r, 4, 5), (;)),
    (:SelectDim, Chain(Dense(4 => 6), ReshapeLayer((2, 3)), SelectDim(2, [1, 3])), randn(r, 4, 5), (;)),
    (:NoOpLayer, Chain(Dense(4 => 6), NoOpLayer()), randn(r, 4, 5), (;)),
    (:WrappedFunction, Chain(Dense(4 => 6), WrappedFunction(x -> x .* x)), randn(r, 4, 5), (;)),
    (:ReverseSequence, Chain(Dense(4 => 6), ReverseSequence()), randn(r, 4, 5), (;)),
    (:ReverseSequence, Chain(Dense(4 => 6), ReverseSequence(1)), randn(r, 4, 5), (;)),
    (:ReverseSequence, Chain(Dense(4 => 6), ReverseSequence(1)), randn(r, 4), (;)),
    (:ReverseSequence, Chain(Dense(4 => 6), ReshapeLayer((2, 3)), ReverseSequence(; ordering=TimeLastIndex())), randn(r, 4, 5), (;)),
    (:ReverseSequence, Chain(Dense(4 => 6), ReshapeLayer((2, 3)), ReverseSequence(; ordering=BatchLastIndex())), randn(r, 4, 5), (;)),
    (:Parallel, Chain(Dense(4 => 4), Parallel(+, Dense(4 => 3), Dense(4 => 3, relu))), randn(r, 4, 5), (;)),
    (:Parallel, Chain(Dense(4 => 4), Parallel(vcat, Dense(4 => 3), Dense(4 => 3, relu))), randn(r, 4, 5), (;)),
    (:Parallel, Parallel(+, Dense(4 => 3), Dense(2 => 3)), (randn(r, 4, 5), randn(r, 2, 5)), (;)),
    (:SkipConnection, SkipConnection(Dense(4 => 4, tanh), +), randn(r, 4, 5), (;)),
    (:BranchLayer, Chain(BranchLayer(Dense(4 => 3), Dense(4 => 2)), Parallel(vcat, NoOpLayer(), NoOpLayer())), randn(r, 4, 5), (;)),
    (:PairwiseFusion, PairwiseFusion(+, Dense(4 => 4), Dense(4 => 4)), (randn(r, 4, 5), randn(r, 4, 5), randn(r, 4, 5)), (;)),
    (:PairwiseFusion, PairwiseFusion(+, Dense(4 => 4), Dense(4 => 4)), randn(r, 4, 5), (;)),
    (:Maxout, Maxout(() -> Dense(4 => 3), 3), randn(r, 4, 5), (;)),
    (:RepeatedLayer, RepeatedLayer(Dense(4 => 4, tanh); repeats=Val(3)), randn(r, 4, 5), (;)),
    (:RepeatedLayer, RepeatedLayer(Parallel(+, Dense(4 => 4, tanh), NoOpLayer()); repeats=Val(2), input_injection=Val(true)), randn(r, 4, 5), (;)),
    (:LayerNorm, Chain(Dense(4 => 6), LayerNorm((6,), relu)), randn(r, 4, 5), (;)),
    (:LayerNorm, Chain(Dense(4 => 6), LayerNorm((6,); dims=1)), randn(r, 4, 5), (;)),
    (:LayerNorm, Chain(Dense(4 => 12), ReshapeLayer((3, 4)), LayerNorm((3, 4); affine=false)), randn(r, 4, 5), (;)),
    (:RMSNorm, Chain(Dense(4 => 6), RMSNorm((6,))), randn(r, 4, 5), (;)),
    (:RMSNorm, Chain(Dense(4 => 6), RMSNorm((6,); affine=false)), randn(r, 4, 5), (;)),
    (:WeightNorm, WeightNorm(Dense(4 => 6), (:weight,)), randn(r, 4, 5), (;)),
    (:WeightNorm, WeightNorm(Dense(4 => 6), (:weight, :bias), (2, 1)), randn(r, 4, 5), (;)),
    (:MultiHeadAttention, MultiHeadAttention(8; nheads=2), randn(r, 8, 5, 3), (;)),
    (:MultiHeadAttention, MultiHeadAttention(8; nheads=2, is_causal=true), randn(r, 8, 5, 3), (;)),
    (:MultiHeadAttention, MultiHeadAttention((8, 6, 4) => (8, 10) => 7; nheads=2), (randn(r, 8, 5, 3), randn(r, 6, 4, 3), randn(r, 4, 4, 3)), (;)),
    (:MultiHeadAttention, MultiHeadAttention(8; nheads=2, is_causal=true), (randn(r, 8, 3, 2), randn(r, 8, 5, 2)), (;)),
    (:MultiHeadAttention, MultiHeadAttention(8; nheads=2), (randn(r, 8, 5, 3), randn(r, 8, 5, 3), randn(r, 8, 5, 3), rand(r, Bool, 5, 5)), (;)),
    (:Embedding, Embedding(5 => 3), [1, 3, 5, 3], (;)),
    (:Embedding, Embedding(5 => 3), 2, (;)),
    (:Embedding, Embedding(5 => 3), [1 3; 5 3], (;)),
    (:Embedding, Embedding((5, 2) => 3), (2, 1), (;)),
    (:Embedding, Embedding((5, 2) => 3), ([1, 3, 5, 3], [1, 2, 2, 1]), (;)),
    (:Embedding, Embedding((5, 2) => 3), ([1 3; 5 3], [1 2; 2 1]), (;)),
    (:SinusoidalPositionalEmbedding, Chain(Dense(2 => 4), SinusoidalPositionalEmbedding(6)), randn(r, 2, 3), (;)),
    (:RotaryPositionalEmbedding, Chain(Dense(8 => 8), ReshapeLayer((4, 2, 5)), RotaryPositionalEmbedding(4; max_sequence_length=8)), randn(r, 8, 5, 3), (;)),
    (:RotaryPositionalEmbedding, Chain(Dense(8 => 8), ReshapeLayer((4, 2, 5)), RotaryPositionalEmbedding(4; max_sequence_length=8, low_memory_variant=false)), randn(r, 8, 5, 3), (;)),
    (:CompactLuxLayer, @compact(d=Dense(4 => 3), w=randn(Float32, 3)) do x
        @return tanh.(d(x)) .* w
    end, randn(r, 4, 5), (;)),
    (:DebugLayer, Lux.Experimental.DebugLayer(Dense(4 => 3); nan_check=:forward), randn(r, 4, 5), (;)),
    (:FrozenLayer, Chain(Dense(4 => 3), Lux.Experimental.freeze(Dense(3 => 3, tanh), (:weight,))), randn(r, 4, 5), (;)),
]
for mode in (:train, :test)
    append!(CASES, [
        (:Dropout, Chain(Dense(4 => 6), Dropout(0.4)), randn(r, 4, 5), (; mode)),
        (:Dropout, Chain(Dense(4 => 6), Dropout(0.4; dims=1)), randn(r, 4, 5), (; mode)),
        (:AlphaDropout, Chain(Dense(4 => 6), AlphaDropout(0.4)), randn(r, 4, 5), (; mode)),
        (:AlphaDropout, Chain(Dense(4 => 6), Parallel(+, AlphaDropout(1.0), Dense(6 => 6))), randn(r, 4, 5), (; mode)),
        (:VariationalHiddenDropout, Chain(Dense(4 => 6), VariationalHiddenDropout(0.4)), randn(r, 4, 5), (; mode, steps=3)),
        (:BatchNorm, Chain(Dense(4 => 6), BatchNorm(6, relu)), randn(r, 4, 5), (; mode, steps=2)),
        (:BatchNorm, Chain(Dense(4 => 6), ReshapeLayer((3, 2)), BatchNorm(2)), randn(r, 4, 5), (; mode, steps=2)),
        (:BatchNorm, Chain(Dense(4 => 6), BatchNorm(6; affine=false, track_stats=false)), randn(r, 4, 5), (; mode)),
        (:GroupNorm, Chain(Dense(4 => 12), ReshapeLayer((3, 4)), GroupNorm(4, 2, tanh)), randn(r, 4, 5), (; mode)),
        (:InstanceNorm, Chain(Dense(4 => 12), ReshapeLayer((3, 4)), InstanceNorm(4)), randn(r, 4, 5), (; mode)),
        (:InstanceNorm, Chain(Dense(4 => 12), ReshapeLayer((3, 4)), InstanceNorm(4; track_stats=true)), randn(r, 4, 5), (; mode, steps=2)),
        (:MultiHeadAttention, MultiHeadAttention(8; nheads=2, attention_dropout_probability=0.3f0, dense_kwargs=(; use_bias=true)), randn(r, 8, 5, 3), (; mode)),
    ])
end
for cell in CELLS
    name = nameof(typeof(cell))
    append!(CASES, [
        (name, cell, randn(r, 3, 5), (;)),
        (name, cell, randn(r, 3), (;)),
        (name, cell, (randn(r, 3, 5), cell_carry(cell, 5)), (;)),
        (:Recurrence, Recurrence(cell), randn(r, 3, 6, 5), (;)),
        (:Recurrence, Recurrence(cell; return_sequence=true), randn(r, 3, 6, 5), (;)),
        (:Recurrence, Recurrence(cell; ordering=TimeLastIndex(), return_sequence=true), randn(r, 3, 5, 6), (;)),
        (:Recurrence, Recurrence(cell), [randn(r, 3, 5) for _ in 1:4], (;)),
        (:StatefulRecurrentCell, StatefulRecurrentCell(cell), randn(r, 3, 5), (; steps=3)),
        (:BidirectionalRNN, BidirectionalRNN(cell), randn(r, 3, 6, 5), (;)),
    ])
end
push!(CASES, (:BidirectionalRNN, BidirectionalRNN(LSTMCell(3 => 4), GRUCell(3 => 4); merge_mode=+), randn(r, 3, 6, 5), (;)))

# conv.jl / pooling.jl (1-3 spatial dimensions); `CrossCor` is `Conv(...; cross_correlation=true)`.
append!(CASES, [
    (:Conv, Conv((3,), 2 => 3, tanh), randn(r, 7, 2, 2), (;)),
    (:Conv, Conv((3, 3), 2 => 4, relu), randn(r, 6, 6, 2, 2), (;)),
    (:Conv, Conv((3, 2), 2 => 4; stride=(2, 1), pad=(1, 0, 1, 1), use_bias=false), randn(r, 7, 6, 2, 2), (;)),
    (:Conv, Conv((3, 3), 2 => 3; pad=SamePad(), dilation=2), randn(r, 7, 7, 2, 2), (;)),
    (:Conv, Conv((3, 3), 4 => 6, sigmoid; groups=2, stride=2, pad=1), randn(r, 6, 6, 4, 2), (;)),
    (:Conv, Conv((3, 3), 2 => 3; cross_correlation=true, pad=SamePad()), randn(r, 5, 6, 2, 2), (;)),
    (:Conv, Conv((2, 2, 2), 2 => 3, relu; stride=2), randn(r, 4, 4, 4, 2, 2), (;)),
    (:ConvTranspose, ConvTranspose((3,), 2 => 3, tanh), randn(r, 5, 2, 2), (;)),
    (:ConvTranspose, ConvTranspose((3, 3), 2 => 3; stride=2, pad=1, outpad=1), randn(r, 4, 4, 2, 2), (;)),
    (:ConvTranspose, ConvTranspose((3, 2), 4 => 2, relu; groups=2, dilation=(2, 1), use_bias=false), randn(r, 4, 5, 4, 2), (;)),
    (:ConvTranspose, ConvTranspose((3, 3), 2 => 3; pad=SamePad(), cross_correlation=true), randn(r, 4, 4, 2, 2), (;)),
    (:ConvTranspose, ConvTranspose((2, 2, 2), 2 => 2; stride=2), randn(r, 3, 3, 3, 2, 1), (;)),
    (:Upsample, Chain(Conv((1, 1), 2 => 2), Upsample(:nearest; scale=2)), randn(r, 3, 4, 2, 2), (;)),
    (:Upsample, Chain(Conv((1,), 2 => 2), Upsample(:nearest; scale=(3,))), randn(r, 3, 2, 2), (;)),
    (:Upsample, Chain(Conv((1, 1), 2 => 2), Upsample(:nearest; size=(6, 8))), randn(r, 3, 4, 2, 2), (;)),
    (:Upsample, Chain(Conv((1, 1), 2 => 2), Upsample(:bilinear; scale=(2, 3))), randn(r, 3, 4, 2, 2), (;)),
    (:Upsample, Chain(Conv((1, 1), 2 => 2), Upsample(:bilinear; size=(5, 7), align_corners=true)), randn(r, 3, 4, 2, 2), (;)),
    (:Upsample, Chain(Conv((1, 1, 1), 2 => 2), Upsample(:trilinear; scale=2)), randn(r, 2, 3, 2, 2, 1), (;)),
    (:Upsample, Chain(Conv((1, 1, 1), 2 => 2), Upsample(:trilinear; size=(3, 5, 4), align_corners=true)), randn(r, 2, 3, 2, 2, 1), (;)),
    (:PixelShuffle, Chain(Conv((3, 3), 2 => 8; pad=1), PixelShuffle(2)), randn(r, 3, 4, 2, 2), (;)),
    (:PixelShuffle, Chain(Conv((3,), 2 => 6; pad=1), PixelShuffle(3)), randn(r, 4, 2, 2), (;)),
    (:MaxPool, Chain(Conv((3, 3), 2 => 3), MaxPool((2, 2))), randn(r, 7, 7, 2, 2), (;)),
    (:MaxPool, Chain(Conv((3,), 2 => 3), MaxPool((3,); stride=1, pad=1)), randn(r, 7, 2, 2), (;)),
    (:MaxPool, Chain(Conv((1, 1, 1), 2 => 2), MaxPool((2, 2, 2); pad=SamePad())), randn(r, 3, 4, 3, 2, 1), (;)),
    (:MeanPool, Chain(Conv((3, 3), 2 => 3), MeanPool((2, 3); stride=(1, 2), pad=1)), randn(r, 7, 7, 2, 2), (;)),
    (:MeanPool, Chain(Conv((3,), 2 => 3), MeanPool((2,); dilation=2)), randn(r, 8, 2, 2), (;)),
    (:LPPool, Chain(Conv((3, 3), 2 => 3), LPPool((2, 2); p=2)), randn(r, 7, 7, 2, 2), (;)),
    (:LPPool, Chain(Conv((3,), 2 => 3, softplus), LPPool((3,); p=3, stride=2)), randn(r, 9, 2, 2), (;)),
    (:GlobalMaxPool, Chain(Conv((3, 3), 2 => 3), GlobalMaxPool()), randn(r, 6, 5, 2, 2), (;)),
    (:GlobalMeanPool, Chain(Conv((3, 3), 2 => 3), GlobalMeanPool()), randn(r, 6, 5, 2, 2), (;)),
    (:GlobalMeanPool, Chain(Conv((3,), 2 => 3), GlobalMeanPool()), randn(r, 6, 2, 2), (;)),
    (:GlobalLPPool, Chain(Conv((3, 3), 2 => 3), GlobalLPPool(; p=2)), randn(r, 6, 5, 2, 2), (;)),
    (:AdaptiveMaxPool, Chain(Conv((3, 3), 2 => 3), AdaptiveMaxPool((2, 3))), randn(r, 6, 8, 2, 2), (;)),
    (:AdaptiveMeanPool, Chain(Conv((3, 3), 2 => 3), AdaptiveMeanPool((3, 2))), randn(r, 8, 6, 2, 2), (;)),
    (:AdaptiveLPPool, Chain(Conv((3, 3), 2 => 3), AdaptiveLPPool((2, 2); p=2)), randn(r, 6, 6, 2, 2), (;)),
    (:FrozenLayer, Chain(Lux.Experimental.freeze(Conv((3, 3), 2 => 3), (:weight,)), Conv((3, 3), 3 => 2)), randn(r, 6, 6, 2, 2), (;)),
])
for mode in (:train, :test)
    push!(CASES, (:BatchNorm, Chain(Conv((3, 3), 2 => 3), BatchNorm(3, relu), Dropout(0.3), MaxPool((2, 2))), randn(r, 6, 6, 2, 3), (; mode, steps=2)))
end

# AlternatePrecision: Float64 model with a Float32 inner layer and vice versa. `prepare`
# gives the inner layer (`layer_2`) parameters of the given type and the rest of the model
# (and the input) the outer type. Tolerances are those of Float32 arithmetic.
alt_prepare(Outer, Inner) = function (ps, st, x)
    outer, inner = Outer === Float64 ? _f64 : _f32, Inner === Float64 ? _f64 : _f32
    ps, st, x = map(outer, (ps, st, x))
    return merge(ps, (; layer_2=inner(ps.layer_2))), merge(st, (; layer_2=inner(st.layer_2))), x
end
alt_model(T, inner=Dense(5 => 5, tanh)) = Chain(Dense(4 => 5, tanh), AlternatePrecision(T, inner), Dense(5 => 3))
for (Outer, Inner) in ((Float64, Float32), (Float32, Float64))
    tol = (; rtol=1e-4, atol=1e-5)
    append!(CASES, [
        (:AlternatePrecision, alt_model(Inner), randn(r, 4, 6), (; prepare=alt_prepare(Outer, Inner), tol...)),
        (:AlternatePrecision, alt_model(Inner, Chain(Dense(5 => 6), BatchNorm(6, relu), Dense(6 => 5))), randn(r, 4, 6),
         (; prepare=alt_prepare(Outer, Inner), steps=2, tol...)),
        # All parameters of the outer type: TenferroLux casts the inner layer's parameters
        # (Lux's plain-array method casts only the input and promotes in the inner layer).
        (:AlternatePrecision, alt_model(Inner), randn(r, 4, 6), (; prepare=alt_prepare(Outer, Outer), tol...)),
    ])
end

# Backends to run the whole table with (TENFERROLUX_BACKENDS=eager to skip traced).
const BACKENDS = Dict("eager" => AutoTenferro(), "traced" => AutoTenferroTraced())
const RUN_BACKENDS = split(get(ENV, "TENFERROLUX_BACKENDS", "eager,traced"), ",")

@testset "TenferroLux" begin
    @testset "coverage table lists every Lux layer" begin
        all_layers = vcat(_layer_names(Lux), _layer_names(Lux.Experimental))
        @test isempty(setdiff(all_layers, keys(COVERAGE)))
        supported = [k for (k, v) in COVERAGE if v === :supported]
        @test isempty(setdiff(supported, unique(first.(CASES))))
    end

    for bname in RUN_BACKENDS
        backend = BACKENDS[bname]
        @testset "layers vs Zygote ($bname)" begin
            for (name, model, x, kw) in CASES
                @testset "$name $(get(kw, :mode, :train))" begin
                    @test check_layer(model, x; backend, kw...)
                end
            end
        end
    end

    @testset "AlternatePrecision casts input and parameters" begin
        seen = Any[]
        probe = WrappedFunction(x -> (push!(seen, eltype(x)); x))
        inner = Chain(probe, Dense(3 => 3, tanh), probe)
        model = Chain(Dense(4 => 3), AlternatePrecision(Float32, inner))
        ref_model = Chain(Dense(4 => 3), AlternatePrecision(Float32, Chain(NoOpLayer(), Dense(3 => 3, tanh), NoOpLayer())))
        ps, st = Lux.setup(Xoshiro(0), model)
        ps, x = _f64(ps), randn(Xoshiro(1), 4, 5)
        w = randn(Xoshiro(2), 3, 5)
        for backend in (BACKENDS[b] for b in RUN_BACKENDS)
            empty!(seen)
            loss, g, _, _ = withgradient(objective, model, ps, st, (x, w); backend)
            # Input and Dense output are Float32 inside, so the Dense parameters were cast.
            @test seen == [Float32, Float32]
            @test loss isa Float64
            @test eltype(g.layer_2.layer_2.weight) === Float64
            # Zygote reference without the (mutating) probes; same parameter structure.
            lref, gref = Zygote.withgradient(p -> objective(ref_model, p, st, (x, w))[1], ps)
            @test loss ≈ lref rtol = 1e-5
            @test _compare(g, only(gref); rtol=1e-4, atol=1e-5)
        end
    end

    @testset "Embedding with one-hot inputs" begin
        e = Embedding(5 => 3)
        ps, st = Lux.setup(Xoshiro(0), e)
        ps = (; weight=Float64.(ps.weight))
        idx = [2, 5, 1, 2]
        onehot = Bool[i == j for i in 1:5, j in idx]
        w = randn(Xoshiro(2), 3, 4)
        for backend in (BACKENDS[b] for b in RUN_BACKENDS)
            loss, g, _, _ = withgradient(objective, e, ps, st, (onehot, w); backend)
            lref, gref = Zygote.withgradient(p -> objective(e, p, st, (idx, w))[1], ps)
            @test loss ≈ lref
            @test g.weight ≈ only(gref).weight
            loss1, g1, _, _ = withgradient(objective, e, ps, st, (onehot[:, 2], w[:, 2]); backend)
            @test loss1 ≈ sum(ps.weight[:, 5] .* w[:, 2])
            @test g1.weight ≈ w[:, 2] * onehot[:, 2]'
        end
    end

    @testset "losses vs Zygote" begin
        model = Dense(4 => 3)
        ps, st = Lux.setup(Xoshiro(0), model)
        x = randn(Xoshiro(3), Float32, 4, 6)
        labels = rand(Xoshiro(4), 1:3, 6)
        y = Float32[labels[j] == i for i in 1:3, j in 1:6]
        losses = [
            logitcrossentropy => CrossEntropyLoss(; logits=Val(true)),
            CrossEntropyLoss(; logits=Val(true)) => CrossEntropyLoss(; logits=Val(true)),
            CrossEntropyLoss(; logits=Val(true), agg=sum) => CrossEntropyLoss(; logits=Val(true), agg=sum),
            mse => MSELoss(),
            MSELoss() => MSELoss(),
            MSELoss(; agg=sum) => MSELoss(; agg=sum),
            MAELoss() => MAELoss(),
        ]
        for backend in (BACKENDS[b] for b in RUN_BACKENDS), (tf, ref) in losses
            obj(lossfn) = (m, p, s, (x, y)) -> (lossfn(first(m(x, p, s)), y), s, (;))
            loss, g, _, _ = withgradient(obj(tf), model, ps, st, (x, y); backend)
            (lref, _, _), back = Zygote.pullback(p -> obj(ref)(model, p, st, (x, y)), ps)
            gref = only(back((one(lref), nothing, nothing)))
            @test loss ≈ lref rtol = 1e-5
            @test _compare(g, gref; rtol=1e-4, atol=1e-6)
        end
    end

    @testset "Lux Training API ($bname)" for bname in RUN_BACKENDS
        backend = BACKENDS[bname]
        rng = Xoshiro(0)
        model = Chain(Dense(6 => 8), BatchNorm(8, relu), Dropout(0.1), Dense(8 => 3))
        ps, st = Lux.setup(rng, model)
        x = randn(rng, Float32, 6, 16)
        labels = rand(rng, 1:3, 16)
        y = Float32[labels[j] == i for i in 1:3, j in 1:16]
        ts = Training.TrainState(model, ps, st, Adam(0.03f0))
        losses = Float32[]
        for _ in 1:40
            _, l, _, ts = Training.single_train_step!(backend, CrossEntropyLoss(; logits=Val(true)), (x, y), ts)
            push!(losses, l)
        end
        @test last(losses) < first(losses) / 2
        leaves = Lux.Functors.fleaves(ts.states)
        @test all(v -> v isa Union{Array,Val,Random.AbstractRNG,Nothing}, leaves)
        @test ts.states.layer_2.running_mean isa Vector{Float32}
        # Test-mode forward pass with plain arrays after training.
        ŷ, _ = model(x, ts.parameters, Lux.testmode(ts.states))
        @test size(ŷ) == (3, 16)
    end
end

# Opt-in GPU parity check (skips unless TENFERRO_TEST_CUDA=1 on a CUDA host).
include("cuda.jl")
# Opt-in CuArray/CUDA.jl check (also needs CUDA.jl and cuDNN in the environment).
include("cuda_arrays.jl")
# Opt-in CUDA-first (LuxCUDA) check.
include("cuda_luxcuda.jl")
