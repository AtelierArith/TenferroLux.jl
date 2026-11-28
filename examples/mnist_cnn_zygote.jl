# Reference: the same MNIST CNN trained with Lux.jl + Zygote.jl.
#
#   julia --project=examples examples/mnist_cnn_zygote.jl [nepochs] [maxsteps]
include(joinpath(@__DIR__, "common.jl"))
using Zygote

nepochs = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 1
maxsteps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : nothing
train_mnist(AutoZygote(), Lux.CrossEntropyLoss(; logits=Val(true)); model=CNN, image=true, nepochs, maxsteps)
