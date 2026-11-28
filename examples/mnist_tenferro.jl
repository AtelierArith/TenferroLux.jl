# MNIST MLP trained with Lux.jl, gradients computed by Tenferro.jl (tenferro-rs AD).
#
#   julia --project=examples examples/mnist_tenferro.jl [nepochs]
include(joinpath(@__DIR__, "common.jl"))
using TenferroLux

nepochs = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3
# logitcrossentropy from TenferroLux works on Tenferro EagerTensors.
train_mnist(AutoTenferro(), logitcrossentropy; nepochs)
