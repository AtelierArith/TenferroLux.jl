# TenferroLux.jl

Train [Lux.jl](https://github.com/LuxDL/Lux.jl) models with
[Tenferro.jl](https://github.com/AtelierArith/Tenferro.jl) automatic differentiation
(tenferro-rs), through the Lux Training API:

```julia
using Lux, Optimisers, TenferroLux

model = Chain(Dense(784 => 128, relu), BatchNorm(128), Dropout(0.1), Dense(128 => 10))
ps, st = Lux.setup(rng, model)
ts = Training.TrainState(model, ps, st, Adam(1f-3))
_, loss, _, ts = Training.single_train_step!(AutoTenferro(), CrossEntropyLoss(; logits=Val(true)), (x, y), ts)
# or AutoTenferroTraced() for tenferro-rs traced graphs
```

`TenferroLux.withgradient(objective, model, ps, st, data; backend)` returns
`(loss, grads, st, stats)` for an objective `objective(model, ps, st, data) -> (loss, st, stats)`.

## Setup

Tenferro.jl is not registered and builds a Rust crate from its `tenferro-rs` submodule, so
TenferroLux expects a Tenferro.jl checkout next to it (`[sources]` points at `../Tenferro.jl`).
Julia 1.13 and a Rust toolchain are required.

```sh
git clone --recurse-submodules https://github.com/AtelierArith/Tenferro.jl.git
git clone https://github.com/AtelierArith/TenferroLux.jl.git
cd TenferroLux.jl
julia --project -e 'using Pkg; Pkg.instantiate(; workspace=true)'
```

The first `using Tenferro` compiles the Rust crate (a few minutes). TenferroLux tracks
Tenferro.jl `main` with tenferro-rs v0.15.0. After updating the Tenferro.jl checkout and its
submodule, run `Pkg.resolve()` so package extensions such as `TenferroFunctorsExt` are picked up.

### GPU

Tenferro.jl can run its eager AD on an NVIDIA GPU (CUDA 12.6+, cuBLAS, cuSOLVER, cuFFT and
cuTENSOR 2.x). Tenferro downloads the CUDA and cuTENSOR artifacts on first GPU use (or uses an
installed toolkit/pip packages), so no `LD_LIBRARY_PATH` or manual cuTENSOR setup is needed.
Select the device with the environment variable or from Julia before the first tensor is
created:

```sh
TENFERRO_DEVICE=cuda julia --project=examples examples/mnist_tenferro.jl 1
TENFERRO_DEVICE=cuda julia --project=examples examples/mnist_cnn_tenferro.jl 1 [maxsteps]
```

```julia
using Tenferro
Tenferro.set_device!(:cuda)   # or set_device!(:cuda, 1)
```

The training loop itself is unchanged. With host arrays, parameters and the batch are
uploaded when the gradient call starts and the gradients come back as Julia arrays; with
`CuArray` parameters and data, contiguous arrays are borrowed read-only through DLPack
(zero-copy, no fresh device allocation) and gradients stay `CuArray`s, so Optimisers.jl
updates the device arrays in place without a host round trip. `withgradient` synchronizes
and releases the borrowed arrays before returning. `Tenferro.transfer_stats()` reports
`borrowed_inputs` and the device/host-fallback counts. The first training step compiles
CUDA kernels and cuTENSOR plans (seconds); later steps reuse them.
`AutoTenferroTraced()` is CPU-only. Float32 is recommended.

### CUDA.jl / LuxCUDA arrays (`gpu_device`)

CUDA.jl arrays work with the usual LuxCUDA code:

```julia
using Lux, LuxCUDA         # CUDA-first, as existing code writes it
using TenferroLux
using Optimisers

dev = gpu_device()
ps, st = Lux.setup(rng, model)
ps, st = dev(ps), dev(st)
x, y = dev(x), dev(y)

ts = Training.TrainState(model, ps, st, Adam(1.0f-3))
Training.single_train_step!(AutoTenferro(), objective, (x, y), ts)
```

CUDA-first code needs a one-time driver preference so CUDA.jl and Tenferro share the system
driver instead of CUDA.jl's bundled one:

```julia
using Pkg
Pkg.add("CUDA_Driver_jll")   # must be a direct dependency for the preference to apply
Pkg.set_preferences!("CUDA_Driver_jll", "compat" => false)
# restart Julia
```

**This is required once per project.** The setting is stored in the project's
`LocalPreferences.toml` (next to its `Project.toml`), not globally, so every project that uses
CUDA-first code needs it once. Projects that only load `TenferroLux` before
`CUDA`/`LuxCUDA` do not need it.

Passing CuArrays selects the CUDA backend automatically when the device was not chosen
explicitly. Contiguous CuArrays on the selected device are imported as read-only borrowed
buffers through DLPack (no copy, no fresh device allocation); gradients are copied
device-to-device, and non-contiguous views and host states use the host path.
Gradients/states keep the CuArray type, so Optimisers.jl updates the device arrays in place.
`withgradient` synchronizes and releases the borrowed arrays before returning. `cuDNN` is
required by MLDataDevices' `gpu_device()` and is provided by `LuxCUDA.jl`. CUDA defaults to
the coalescing VMM caching allocator (`vmm`), which retains freed blocks for reuse. Call
`Tenferro.trim_cuda_pool!()` to release idle cached GPU memory back to CUDA.jl or set
`TENFERRO_CUDA_ALLOCATOR=pool` before opening the CUDA engine.

## How it works

- `ps` is differentiated directly as a nested `NamedTuple` with
  `DifferentiationInterface.value_and_gradient(f, backend, ps, Constant(st), Constant(data))`
  (`AutoTenferro()` or `AutoTenferroTraced()`); `grads` has the structure of `ps`.
- Inside the objective, parameters are `EagerTensor`s/`TracedTensor`s. The model input
  (the first element of `data`) is converted with `Tenferro.constant` to constant tensors
  of the same context:
  floating-point arrays, also inside tuples/named tuples/vectors of arrays. Integer and
  `Bool` arrays (embedding indices, one-hot inputs, masks) stay Julia arrays; targets
  (the remaining elements of `data`) are passed as they are.
- States keep their array type across calls. Running statistics are computed from tensor
  values with `Array(...)` inside the differentiated function, and `withgradient` converts
  the returned `st`/`stats` back to the array type of the input states, so `CuArray` states
  stay on the device. Dropout masks and RNN initial states are drawn by Lux/LuxLib's own
  code on plain proxy arrays of the input's size (so the random numbers match the
  plain-array path). Tensors are Functors leaves through Tenferro's Functors extension
  (Functors is loaded by Lux).
- Lux layers that restrict their input to `x::AbstractArray` (Tenferro tensors are not
  `AbstractArray`s) get methods for tensor inputs that follow Lux's code. The LuxLib API
  functions those layers call (`fused_dense_bias_activation`, `bias_activation`,
  `batchnorm`, `layernorm`, `groupnorm`, `instancenorm`, `dropout`, `alpha_dropout`,
  `batched_matmul`, `scaled_dot_product_attention`) get tensor methods composed from
  differentiable Tenferro operations. `Conv`/`ConvTranspose` build their `DenseConvDims`
  from sizes and call Tenferro's `NNlib.conv`/`NNlib.∇conv_data` directly, then add the
  bias and apply the activation (LuxLib's `fused_conv_bias_activation` fallback uses
  `similar` + `conv!`, which tensors do not have); `Upsample` dispatches to Tenferro's
  `NNlib.upsample_*`; pooling layers, `PixelShuffle`, the containers (incl. `Maxout`) and
  tuple-of-index `Embedding` (Tenferro's `NNlib.gather`) need no extra methods. Activations are NNlib's, through Tenferro's NNlib
  extension (`NNlib.fast_act` returns the activation itself for tensors).
- Lux losses `CrossEntropyLoss(; logits=Val(true))`, `MSELoss`, `MAELoss` (any `agg`) work on
  tensors, as do the exported `logitcrossentropy` and `mse`.

## Layer coverage

Each supported layer is tested in forward and gradient against Zygote on the same plain-array
model (Float64, `rtol = 1e-8`; `AlternatePrecision` with Float32 arithmetic inside,
`rtol = 1e-4`), for both `AutoTenferro()` and `AutoTenferroTraced()`, and in
training and test mode where the layer has one. States returned by stateful layers are
compared too. `test/runtests.jl` checks that this table lists every layer type exported by
Lux.

| Layer | Status | Notes |
|---|---|---|
| `Dense` | supported | vector, matrix and N-d inputs, with/without bias |
| `Scale` | supported | with/without bias |
| `Bilinear` | supported | tuple input, single input, N-d inputs |
| `ReshapeLayer`, `FlattenLayer` (both `N`), `SelectDim` (integer and vector index), `NoOpLayer`, `WrappedFunction` | supported | `WrappedFunction` needs a function built from Tenferro operations |
| `ReverseSequence` | supported | `dim = nothing`, an integer, `TimeLastIndex`, `BatchLastIndex` |
| `AlternatePrecision` | supported | Float64 model with a Float32 inner layer and vice versa, incl. a stateful inner `BatchNorm`; the input **and the floating-point parameters** are cast to `T` (differentiable `T.(x)`), the output is cast back. Lux's plain-array method casts only the input, so with parameters of the outer type the inner layer computes in `T` here but in the promoted type with plain arrays |
| `Chain`, `Parallel`, `SkipConnection`, `BranchLayer`, `PairwiseFusion`, `RepeatedLayer` | supported | generic Lux code |
| `Maxout` | supported | generic Lux code (n-ary `max.`) |
| `Dropout` (`dims`), `AlphaDropout` (incl. `p = 1`, Lux's `zero.(x)`), `VariationalHiddenDropout` | supported | train/test mode; masks are plain arrays from LuxLib's RNG code |
| `BatchNorm` | supported | train/test mode, running statistics updated in `st`, `track_stats`, `affine` |
| `GroupNorm`, `LayerNorm` (`dims`, `affine`), `RMSNorm`, `WeightNorm` | supported | |
| `InstanceNorm` | supported | with and without `track_stats` |
| `RNNCell`, `LSTMCell`, `GRUCell` | supported | batched/vector input, explicit carry, trainable initial states, `use_bias` |
| `Recurrence` | supported | `return_sequence` both, `BatchLastIndex`/`TimeLastIndex`, vector-of-arrays input |
| `StatefulRecurrentCell` | supported | carry kept in `st` as plain arrays between calls |
| `BidirectionalRNN` | supported | incl. different backward cell and `merge_mode` |
| `MultiHeadAttention` | supported | self/cross attention, `is_causal`, Bool mask, attention dropout, different q/k/v dims |
| `Embedding` | supported | integer, integer array, tuple of integers / index arrays; one-hot `Bool` inputs give `weight * x` (Lux itself rejects one-hot inputs) |
| `SinusoidalPositionalEmbedding`, `RotaryPositionalEmbedding` (both cache variants) | supported | |
| `@compact` (`CompactLuxLayer`), `Experimental.DebugLayer`, `Experimental.FrozenLayer` | supported | frozen parameters stay plain arrays mixed with tensors |
| `Conv` (incl. `CrossCor` = `Conv(...; cross_correlation=true)`) | supported | 1-D/2-D/3-D, stride, asymmetric pad, `SamePad`, dilation, groups, with/without bias, activation, frozen weight |
| `ConvTranspose` | supported | 1-D/2-D/3-D, stride, pad, `SamePad`, `outpad`, dilation, groups, `cross_correlation`, with/without bias |
| `Upsample` | supported | `:nearest` (scale number/tuple, `size`), `:bilinear`, `:trilinear` (scale or `size`, `align_corners` both) |
| `PixelShuffle` | supported | 1-D and 2-D; generic Lux code on Tenferro's `pixel_shuffle` |
| `MaxPool`, `MeanPool`, `LPPool` | supported | 1-D/2-D/3-D, stride, pad, `SamePad`, dilation; generic Lux code on Tenferro's `PoolDims`/`maxpool`/`meanpool`/`lpnormpool`. `LPPool` gives NaN gradients on all-zero windows and, for odd `p`, needs nonnegative inputs (NNlib throws a `DomainError` on plain arrays too) |
| `GlobalMaxPool`, `GlobalMeanPool`, `GlobalLPPool`, `AdaptiveMaxPool`, `AdaptiveMeanPool`, `AdaptiveLPPool` | supported | generic Lux code |
| `FluxLayer`, `SimpleChainsLayer` | not applicable | wrap other frameworks' models |

## Tenferro.jl API used

TenferroLux uses only Tenferro's public API: `EagerTensor`, `TracedTensor`, `EagerScalar`
(eager scalar results such as `sum(x)`, converted to numbers when left in returned
states/stats), `AutoTenferro`, `AutoTenferroTraced`, `Tenferro.constant`,
`Tenferro.DifferentiableElement` (which model inputs become constant tensors), and the
array/NNlib interface.

## Limitations

- Needs a Tenferro.jl with `TenferroFunctorsExt` (PR #30). A Manifest resolved against an
  older Tenferro does not list the extension, tensors are then not Functors leaves and Lux's
  tree utilities recurse into them; run `Pkg.resolve()` after updating the checkout.
- At least one floating-point parameter array must be differentiated (the context of the
  model input is taken from a parameter tensor); a model whose parameters are all frozen
  throws an `ArgumentError`.
- `WrappedFunction`/activations must be built from operations Tenferro lowers (NNlib
  activations, dotted arithmetic, ...); broadcasting an arbitrary closure throws Tenferro's
  `ArgumentError`.
- LuxLib's `training = nothing` ("training if inside AD") is treated as training for tensors.
- Each `Array(...)` of a traced tensor (running statistics) compiles and executes the graph.
- On CUDA, only `AutoTenferro()` is supported (traced graphs are CPU-only). The bridge's
  fused dense/cross-entropy/ReLU/window kernels are CPU-only, so those operations use generic
  compositions of core ops on the GPU (`sigmoid`, `swish`, `softplus`, `gelu_erf` and
  `gelu_tanh` run directly through tenferro-rs on CUDA): correct and differentiable, though
  the composed paths are slower than the CPU kernels. Parameters and states keep their array
  type (`Array` or `CuArray`) and cross the bus once per step; a device-resident parameter
  workspace is not implemented yet.
- Tensors are immutable (`similar` throws by design), so LuxLib/Lux helpers that draw random
  numbers into `similar(x)` (dropout masks, RNN initial states) run on plain proxy arrays of
  the input's size; the random numbers match the plain-array path.

## Tests and examples

```sh
julia --project=test test/runtests.jl            # TENFERROLUX_BACKENDS=eager to skip traced
julia --project=examples examples/mnist_tenferro.jl 1 [maxsteps]
julia --project=examples examples/mnist_zygote.jl 1 [maxsteps]
julia --project=examples examples/mnist_cnn_tenferro.jl 1 [maxsteps] [eager|traced]
julia --project=examples examples/mnist_cnn_zygote.jl 1 [maxsteps]
```

Add `TENFERRO_DEVICE=cuda` to run the Tenferro examples on a GPU. The CUDA tests are
opt-in:

```sh
TENFERRO_TEST_CUDA=1 julia --project=test test/cuda.jl        # host-array parity
TENFERRO_TEST_CUDA=1 julia --project=test test/cuda_arrays.jl # CuArray/gpu_device (needs CUDA.jl + cuDNN)
TENFERRO_TEST_CUDA=1 julia --project=test test/cuda_luxcuda.jl # CUDA-first LuxCUDA
```

`cuda_arrays.jl` loads TenferroLux before CUDA.jl, so it works without the driver preference;
`cuda_luxcuda.jl` loads LuxCUDA first and needs the preference described above.

The CNN examples train `Conv(5×5, 1=>8, relu) → MaxPool(2) → Conv(3×3, 8=>16, relu) →
MaxPool(2) → FlattenLayer → Dense(400=>10)` on 28×28×1×N images.

`[sources]` point at a Tenferro.jl checkout in `../Tenferro.jl` (see Setup).

### CPU benchmarks

For the MNIST CNN with `AutoTenferroTraced()`, start with these settings before warm-up.

```julia
using LinearAlgebra, Tenferro

BLAS.set_num_threads(1)
Tenferro.set_num_threads(4)
```

With tenferro-rs v0.15.0 on an Intel Core i9-9900K, a batch of 512 Float32 images
took about 39 ms per `withgradient` call with this setup and 55–57 ms with both
thread counts set to eight.

[benchmark_step.jl](examples/benchmark_step.jl) defaults to four Tenferro workers
and a batch of 128. BLAS uses one thread throughout, including the Zygote runs.
Optional positional arguments set the Tenferro worker counts to benchmark.
To run the batch of 512 described above, use the following command from the project root.

```sh
TENFERROLUX_BATCH_SIZE=512 julia --threads=1 --project=examples examples/benchmark_step.jl
```
