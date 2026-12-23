# AGENTS.md

Guidance for coding agents working on TenferroLux.jl.

## What this repository is

TenferroLux trains Lux.jl models with Tenferro.jl's `AutoTenferro` (eager) and
`AutoTenferroTraced` (traced) backends through the Lux Training API. Its reason to exist is
layer coverage: Lux layers that restrict inputs to `AbstractArray` get methods for Tenferro
tensors, built from differentiable Tenferro operations, and each is checked against Zygote on
the same plain-array model.

## Layout

- `src/TenferroLux.jl`, `src/training.jl` — module and `withgradient`/`compute_gradients_impl`.
- `src/luxlib.jl` — LuxLib API methods (dense, conv helpers, normalization, dropout, batched
  matmul, attention).
- `src/layers/` — basic/normalize/recurrent/embedding/conv overrides.
- `src/losses.jl` — Tenferro losses.
- `examples/` — MNIST MLP/CNN, Tenferro and Zygote references, and `benchmark_step.jl`.
- `test/runtests.jl` — coverage table and `CASES` compared with Zygote; `test/cuda*.jl` are
  opt-in.

## Setup

Tenferro.jl is not registered: keep a checkout at `../Tenferro.jl` (the `[sources]` entry).
Its tenferro-rs submodule is pinned to v0.15.0. Use Julia 1.13+ and a Rust toolchain.

```sh
julia --project -e 'using Pkg; Pkg.instantiate(; workspace=true)'
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
```

The first `using Tenferro` compiles the Rust crate. After Tenferro changes, run
`Pkg.resolve()` here so extension/dependency changes are picked up.

## Tests and examples

- Full suite: `julia --project=test test/runtests.jl` (`TENFERROLUX_BACKENDS=eager` skips the
  traced backend).
- Single case: add it to `CASES` and list the layer in `COVERAGE` (the suite checks that every
  Lux layer type appears). `test/harness.jl` compares loss, parameter gradients and states with
  Zygote.
- Examples:
  `julia --project=examples examples/mnist_tenferro.jl 1 [maxsteps]`,
  `... mnist_cnn_tenferro.jl 1 [maxsteps] [eager|traced]`.
- CUDA examples: prefix `TENFERRO_DEVICE=cuda`; the first step compiles kernels (seconds).
- CUDA tests (opt-in):
  `TENFERRO_TEST_CUDA=1 julia --project=test test/cuda.jl` (host-array parity),
  `test/cuda_arrays.jl` (CuArray/`gpu_device`, needs CUDA.jl + cuDNN),
  `test/cuda_luxcuda.jl` (CUDA-first LuxCUDA).

## GPU rules

- Tenferro owns the CUDA engine and the CUDA libraries. Do not add CUDA.jl as a package
  dependency (LuxCUDA/CUDA.jl are only test/example environments).
- `CuArray` parameters, states and inputs are supported. Contiguous CuArrays on the selected
  device are borrowed read-only through DLPack (zero-copy, no fresh device allocation), and
  gradients use Tenferro's device-to-device path (`Tenferro.transfer_stats()` reports
  `borrowed_inputs`, `device_gradients` and `host_fallbacks`); host states and non-contiguous
  views fall back to the host. `withgradient` synchronizes and releases borrowed arrays before
  returning, converts states back to the input state's array type (`CuArray` stays on the
  device), and returns gradients in the parameter array type. Keep
  `_like_state`/`_materialize_like`/`_match_inputs` behavior when touching training or
  autodiff paths.
- The BatchNorm/InstanceNorm running-statistic update runs on the host (`_host_copy`) before
  the state is converted back; a `CuArray` mixed with a host mean must not reach a kernel.
- Tenferro's fused dense/xent/ReLU/window kernels are CPU-only; the GPU uses generic
  compositions (`sigmoid`, `swish`, `softplus`, `gelu_erf` and `gelu_tanh` run natively
  through tenferro-rs on CUDA as well). Do not gate layer coverage on the CPU-only fused paths.
- Tenferro defaults to tenferro-rs's coalescing VMM caching allocator
  (`TENFERRO_CUDA_ALLOCATOR=vmm`), which retains freed device blocks for reuse. When sharing
  GPU memory with CUDA.jl / LuxCUDA, call `Tenferro.trim_cuda_pool!()` to release idle cached
  pages, or set `TENFERRO_CUDA_ALLOCATOR=pool` before opening the CUDA engine.
- CUDA-first code (existing `using Lux, LuxCUDA` order) needs the one-time, per-project
  `CUDA_Driver_jll` `compat = false` preference (direct dependency; stored in the project's
  `LocalPreferences.toml`) so CUDA.jl and Tenferro share the system driver; otherwise
  TenferroLux must be loaded before CUDA.
- `AutoTenferroTraced()` is CPU-only.

## Conventions

- Every supported Lux layer needs a `COVERAGE` entry and a `CASES` case; the Zygote parity
  test is the source of truth (Float64, `rtol = 1e-8`; `AlternatePrecision` uses `1e-4`).
- Use `Tenferro.constant` for host constants; tensors are Functors leaves.
- Keep CPU paths fast: avoid `Array`/host round-trips on host inputs. GPU conversions belong in
  the `AbstractGPUArray` methods.
- Tensors are immutable (`similar` throws); Lux/LuxLib RNG helpers use host proxy arrays whose
  random numbers match the plain-array path.
- Follow the surrounding style; keep changes focused and add comments for non-obvious
  device/state lifetime behavior.
