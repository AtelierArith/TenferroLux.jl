# MNIST MLP trained with Lux.jl, gradients computed by Tenferro.jl (tenferro-rs AD).
#
#   julia --project=examples examples/mnist_tenferro.jl [nepochs] [maxsteps]
#
# Set TENFERRO_DEVICE=cuda (and the CUDA runtime on LD_LIBRARY_PATH) to train on a GPU.
include(joinpath(@__DIR__, "common.jl"))
using TenferroLux

nepochs = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3
maxsteps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : nothing
# logitcrossentropy from TenferroLux works on Tenferro EagerTensors.
train_mnist(AutoTenferro(), logitcrossentropy; nepochs, maxsteps)
