using Test, Random
using TenferroLux

# Opt-in: needs CUDA.jl and cuDNN (for MLDataDevices' gpu_device) in the active
# environment. TenferroLux must be loaded before CUDA so the system CUDA driver is
# loaded before CUDA.jl's bundled one.
const CUDA_ARRAY_TESTS =
    get(ENV, "TENFERRO_TEST_CUDA", "0") == "1" && Base.find_package("CUDA") !== nothing

if !CUDA_ARRAY_TESTS
    @info "CuArray tests skipped (needs TENFERRO_TEST_CUDA=1, CUDA.jl and cuDNN)"
else
    using CUDA, cuDNN, Lux, Optimisers
    using TenferroLux: withgradient
    import Tenferro

    @testset "CuArray training" begin
        dev = gpu_device()
        model = Chain(Dense(8 => 4, relu), BatchNorm(4), Dense(4 => 3))
        ps0, st0 = Lux.setup(Xoshiro(1), model)
        ps = dev(ps0)
        st = dev(st0)
        @test ps.layer_1.weight isa CuArray

        x0 = randn(Xoshiro(2), Float32, 8, 5)
        y0 = zeros(Float32, 3, 5)
        for j in 1:5
            y0[(j - 1) % 3 + 1, j] = 1
        end
        x = dev(x0)
        y = dev(y0)

        objective(m, p, s, (x, y)) = (logitcrossentropy(first(m(x, p, s)), y), s, (;))

        Tenferro.set_device!(:cpu)
        loss_cpu, grads_cpu, _, _ = withgradient(objective, model, ps0, st0, (x0, y0))
        Tenferro.set_device!(:cuda)
        Tenferro.reset_transfer_stats!()
        loss, grads, states, _ = withgradient(objective, model, ps, st, (x, y))
        stats = Tenferro.transfer_stats()
        @test stats.borrowed_inputs > 0
        @test stats.device_inputs == 0
        @test stats.device_gradients > 0
        @test stats.host_fallbacks == 0
        @test grads.layer_1.weight isa CuArray
        @test loss isa Float32
        @test loss ≈ loss_cpu rtol = 1e-4
        @test Array(grads.layer_1.weight) ≈ grads_cpu.layer_1.weight rtol = 1e-4
        @test states.layer_1 isa NamedTuple

        ts = Training.TrainState(model, ps, st, Adam(1.0f-3))
        result = Training.single_train_step!(AutoTenferro(), objective, (x, y), ts)
        @test result[4].parameters.layer_1.weight isa CuArray
        @test result[4].states.layer_2.running_mean isa CuArray
        @test result[2] isa Float32
        @test Tenferro.trim_cuda_pool!() === nothing
    end
end
