"""
    TenferroLux

Glue between [Lux.jl](https://github.com/LuxDL/Lux.jl) and Tenferro.jl: train Lux models
with `AutoTenferro()` (eager tenferro-rs AD) or `AutoTenferroTraced()` (traced graphs).

Inside a gradient computation the parameters are `EagerTensor`s/`TracedTensor`s, the
floating-point model input is a constant tensor of the same context, and states are
materialized during the call and returned in the input state's array type (`Array` or
`CuArray`). This package adds the Lux layer and LuxLib methods that Lux restricts to
`AbstractArray` (Tenferro tensors are not `AbstractArray`s), written with differentiable
Tenferro operations.
"""
module TenferroLux

using DifferentiationInterface: DifferentiationInterface
using Lux: Lux
using LuxCore: LuxCore
using LuxLib: LuxLib
using NNlib: NNlib
using Random: AbstractRNG
using Setfield: @set!
using Static: Static
using Statistics: Statistics, mean, var
using Tenferro: Tenferro, AutoTenferro, AutoTenferroTraced, EagerTensor, TracedTensor
using GPUArraysCore: AbstractGPUArray

export AutoTenferro, AutoTenferroTraced, logitcrossentropy, mse

const DI = DifferentiationInterface

include("tensors.jl")
include("training.jl")
include("luxlib.jl")
include("layers/basic.jl")
include("layers/normalize.jl")
include("layers/recurrent.jl")
include("layers/embedding.jl")
include("layers/conv.jl")
include("losses.jl")

end # module TenferroLux
