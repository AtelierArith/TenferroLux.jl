using Test, Random

# The CUDA-first case: Lux/LuxCUDA load CUDA.jl before TenferroLux, as existing
# LuxCUDA code does. This works when CUDA.jl uses the system driver, i.e. with
# `Pkg.set_preferences!("CUDA_Driver_jll", "compat" => false)` and CUDA_Driver_jll
# as a direct dependency.
const LUXCUDA_TESTS =
    get(ENV, "TENFERRO_TEST_CUDA", "0") == "1" && Base.find_package("LuxCUDA") !== nothing

if !LUXCUDA_TESTS
    @info "LuxCUDA-first test skipped (needs TENFERRO_TEST_CUDA=1 and LuxCUDA)"
else
    using Lux, LuxCUDA
    using TenferroLux
    import Tenferro
    using Optimisers

    if Tenferro.cuda_device_count() == 0
        @info "LuxCUDA-first test skipped: CUDA.jl is using its bundled driver. " *
              "Set `Pkg.set_preferences!(\"CUDA_Driver_jll\", \"compat\" => false)` " *
              "(with CUDA_Driver_jll as a direct dependency) and restart."
    else
        @testset "LuxCUDA-first training" begin
            dev = gpu_device()
            model = Chain(Dense(8 => 4, relu), BatchNorm(4), Dense(4 => 3))
            ps, st = Lux.setup(Xoshiro(1), model)
            ps = dev(ps)
            st = dev(st)
            x = dev(randn(Xoshiro(2), Float32, 8, 5))
            y0 = zeros(Float32, 3, 5)
            for j in 1:5
                y0[(j - 1) % 3 + 1, j] = 1
            end
            y = dev(y0)
            objective(m, p, s, (x, y)) = (logitcrossentropy(first(m(x, p, s)), y), s, (;))
            ts = Training.TrainState(model, ps, st, Adam(1.0f-3))
            result = Training.single_train_step!(AutoTenferro(), objective, (x, y), ts)
            @test result[4].parameters.layer_1.weight isa CuArray
            @test result[4].states.layer_2.running_mean isa CuArray
            @test result[2] isa Float32
        end
    end
end
