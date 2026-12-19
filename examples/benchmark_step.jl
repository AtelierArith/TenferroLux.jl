# Training-step benchmark: TenferroLux.withgradient vs Zygote on the MNIST MLP and CNN
# (Float32, batch 128 by default). BLAS uses one thread for all backends.
#
#     julia --threads=1 --project=examples examples/benchmark_step.jl [tenferro_threads...]  # default: 4
#
# Prints median and minimum milliseconds per step. Julia itself runs single-threaded.
ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"
using Lux, Random, Statistics, Printf, LinearAlgebra, Zygote, TenferroLux, Tenferro
using MLDatasets: MNIST
using OneHotArrays: onehotbatch

include(joinpath(@__DIR__, "common.jl"))  # MLP, CNN

const THREADS = isempty(ARGS) ? [4] : parse.(Int, ARGS)
const BATCH = parse(Int, get(ENV, "TENFERROLUX_BATCH_SIZE", "128"))

d = MNIST(Float32, :train)
1 <= BATCH <= length(d.targets) || throw(ArgumentError("TENFERROLUX_BATCH_SIZE must be between 1 and $(length(d.targets))"))
const X = reshape(d.features, 784, :)[:, 1:BATCH]
const Y = Float32.(onehotbatch(d.targets[1:BATCH], 0:9))
const XI = reshape(X, 28, 28, 1, :)
const CELOSS = CrossEntropyLoss(; logits=Val(true))

objective(model, ps, st, (x, y)) = (CELOSS(first(model(x, ps, st)), y), st, (;))

# Median/minimum wall time (ms) of `f()` over `n` runs after `warmup` runs.
function timeit(f; n, warmup=3)
    for _ in 1:warmup
        f()
    end
    GC.gc()
    ts = [1e3 * @elapsed(f()) for _ in 1:n]
    return median(ts), minimum(ts)
end

report(name, (med, mn)) = (@printf("  %-22s median %8.3f ms  min %8.3f ms\n", name, med, mn); flush(stdout))

const DEVICE = Tenferro.device()
# Thread counts apply to the CPU engine; the CUDA engine runs one configuration and
# the traced backend is CPU-only.
const RUNS = DEVICE === :cpu ? THREADS : [1]
const BACKENDS = DEVICE === :cpu ? (AutoTenferro(), AutoTenferroTraced()) : (AutoTenferro(),)

BLAS.set_num_threads(1)
for nt in RUNS
    Tenferro.set_num_threads(nt)
    @printf "device = %s, batch = %d (BLAS %d, Tenferro %d, Julia %d)\n" DEVICE BATCH BLAS.get_num_threads() Tenferro.num_threads() Threads.nthreads()
    for (name, model, x, n) in (("MLP", MLP, X, 200), ("CNN", CNN, XI, 30))
        ps, st = Lux.setup(Xoshiro(42), model)
        println(" ", name)
        report("Zygote", timeit(() -> Zygote.withgradient(p -> first(objective(model, p, st, (x, Y))), ps); n))
        for backend in BACKENDS
            report(string(nameof(typeof(backend))),
                   timeit(() -> TenferroLux.withgradient(objective, model, ps, st, (x, Y); backend); n))
        end
    end
end
