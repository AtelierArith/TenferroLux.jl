using Test, Random, Lux, Tenferro
using TenferroLux
using TenferroLux: withgradient

# Opt-in: needs an NVIDIA driver, the CUDA runtime libraries and cuTENSOR (see the
# Tenferro README). Run with TENFERRO_TEST_CUDA=1 on a GPU host.
const CUDA_TESTS = get(ENV, "TENFERRO_TEST_CUDA", "0") == "1" && Tenferro.cuda_device_count() > 0

function _leaves!(out, x::AbstractArray)
    push!(out, x)
    out
end
function _leaves!(out, x::Union{Tuple,NamedTuple})
    foreach(v -> _leaves!(out, v), values(x))
    out
end
_leaves(x) = _leaves!(Any[], x)

_maxdiff(a, b) = maximum(maximum(abs.(x .- y)) for (x, y) in zip(_leaves(a), _leaves(b)))

if !CUDA_TESTS
    @info "TenferroLux CUDA tests skipped (set TENFERRO_TEST_CUDA=1 on a CUDA host)"
else
    @testset "CUDA training parity" begin
        r = Xoshiro(21)
        x = randn(r, Float32, 12, 12, 1, 6)
        y = zeros(Float32, 10, 6)
        y[1, :] .= 1
        model = Chain(Conv((3, 3), 1 => 4, relu), MaxPool((2, 2)), FlattenLayer(), Dense(4 * 5 * 5 => 10))
        ps, st = Lux.setup(Xoshiro(22), model)
        objective(m, p, s, (x, y)) = (logitcrossentropy(first(m(x, p, s)), y), s, (;))

        Tenferro.set_device!(:cpu)
        loss_cpu, grads_cpu, _, _ = withgradient(objective, model, ps, st, (x, y))
        Tenferro.set_device!(:cuda)
        loss_gpu, grads_gpu, _, _ = withgradient(objective, model, ps, st, (x, y))
        Tenferro.set_device!(:cpu)

        @test loss_gpu ≈ loss_cpu rtol = 1e-4
        @test _maxdiff(grads_gpu, grads_cpu) < 1e-4
    end
end
