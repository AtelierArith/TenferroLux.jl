# Shared MNIST setup and training loop for the MLP (mnist_tenferro.jl / mnist_zygote.jl)
# and CNN (mnist_cnn_tenferro.jl / mnist_cnn_zygote.jl) examples.
ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"

using Lux, Random, Optimisers, Statistics, Printf
import Tenferro
using MLDatasets: MNIST
using OneHotArrays: onehotbatch, onecold

# `image = true` keeps the images as 28 × 28 × 1 × N (WHCN) for convolutional models.
function load_mnist(split; image=false)
    d = MNIST(Float32, split)
    x = image ? reshape(d.features, 28, 28, 1, :) : reshape(d.features, 28 * 28, :)  # 28×28×1×N or 784×N
    y = Float32.(onehotbatch(d.targets, 0:9))           # 10 × N (dense)
    return x, y, d.targets
end

const MLP = Chain(Dense(784 => 128, relu), Dense(128 => 64, relu), Dense(64 => 10))
const CNN = Chain(
    Conv((5, 5), 1 => 8, relu), MaxPool((2, 2)),     # 24 × 24 × 8 → 12 × 12 × 8
    Conv((3, 3), 8 => 16, relu), MaxPool((2, 2)),    # 10 × 10 × 16 → 5 × 5 × 16
    FlattenLayer(), Dense(400 => 10),
)

# `image = true` feeds 28 × 28 × 1 × N images (convolutional models) instead of 784 × N.
# `maxsteps` limits the number of training steps per epoch (`nothing`: whole epoch).
function train_mnist(backend, lossfn; model=MLP, image=false, nepochs=3, batchsize=128, maxsteps=nothing)
    xtrain, ytrain, _ = load_mnist(:train; image)
    xtest, _, ttest = load_mnist(:test; image)
    batch(x, idx) = image ? x[:, :, :, idx] : x[:, idx]

    ps, st = Lux.setup(Xoshiro(42), model)

    function objective(model, ps, st, (x, y))
        ŷ, st = model(x, ps, st)
        return lossfn(ŷ, y), st, (;)
    end

    # Evaluation uses the normal Lux forward pass with plain Julia arrays.
    accuracy(ps, st) = mean(onecold(first(model(xtest, ps, Lux.testmode(st))), 0:9) .== ttest)

    ts = Training.TrainState(model, ps, st, Adam(1.0f-3))
    N = size(xtrain, ndims(xtrain))
    rng = Xoshiro(0)

    device = backend isa AutoZygote ? "cpu (Zygote)" : Tenferro.device()
    @printf "backend = %s, device = %s, initial test accuracy = %.4f\n" nameof(typeof(backend)) device accuracy(ps, st)
    for epoch in 1:nepochs
        perm = randperm(rng, N)
        losses = Float32[]
        starts = 1:batchsize:(N - batchsize + 1)
        maxsteps === nothing || (starts = first(starts, maxsteps))
        t = @elapsed for i in starts
            idx = perm[i:(i + batchsize - 1)]
            _, l, _, ts = Training.single_train_step!(
                backend, objective, (batch(xtrain, idx), ytrain[:, idx]), ts
            )
            push!(losses, l)
        end
        @printf "epoch %d: %d steps, train loss = %.4f, test accuracy = %.4f, time = %.1fs (%.1f ms/step)\n" epoch length(losses) mean(losses) accuracy(ts.parameters, ts.states) t 1000t / length(losses)
    end
    return ts
end
