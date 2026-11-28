# Reference: the same MNIST MLP trained with Lux.jl + Zygote.jl.
#
#   julia --project=examples examples/mnist_zygote.jl [nepochs]
include(joinpath(@__DIR__, "common.jl"))
using Zygote

nepochs = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3
train_mnist(AutoZygote(), Lux.CrossEntropyLoss(; logits=Val(true)); nepochs)
