# MNIST CNN (Conv → MaxPool → Conv → MaxPool → Dense) trained with Lux.jl, gradients
# computed by Tenferro.jl (tenferro-rs AD).
#
#   julia --project=examples examples/mnist_cnn_tenferro.jl [nepochs] [maxsteps] [eager|traced]
include(joinpath(@__DIR__, "common.jl"))
using TenferroLux

nepochs = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 1
maxsteps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : nothing
backend = get(ARGS, 3, "eager") == "traced" ? AutoTenferroTraced() : AutoTenferro()
train_mnist(backend, logitcrossentropy; model=CNN, image=true, nepochs, maxsteps)
