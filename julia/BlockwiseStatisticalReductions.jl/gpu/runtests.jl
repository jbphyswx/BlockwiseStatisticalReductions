# CUDA tests. Run on a machine with a device:
#
#   julia --project=gpu gpu/runtests.jl
#
# The kernels themselves are covered without hardware by test/test_gpu.jl, which runs them on JLArray.
# What only a device can check is that the plan is allocated in device memory and that results never
# leave it.

using Test: Test
using Random: Random
using CUDA: CUDA
using KernelAbstractions: KernelAbstractions as KA
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using ComputationalBackends: ComputationalBackends as CB

if !CUDA.functional()
    @warn "no CUDA device; skipping" CUDA.functional()
    exit(0)
end

CUDA.versioninfo()
Random.seed!(51)
const GPU = CB.GPUBackend(CUDA.CUDABackend())
const HOST = CB.SerialBackend()

Test.@testset "CUDA" begin
    Test.@testset "results match the host and stay on the device" begin
        x = randn(512, 384); y = randn(512, 384)
        gx, gy = CUDA.CuArray(x), CUDA.CuArray(y)
        stats = (BSR.Mean(), BSR.Var(), BSR.Min(), BSR.Max())
        for scales in ([4, 8, 16], [(6, 4), (12, 8)])
            h = BSR.blockstats(x, scales; stats = stats, backend = HOST)
            g = BSR.blockstats(gx, scales; stats = stats, backend = GPU)
            for w in BSR.windows(h), k in keys(h[w])
                Test.@test g[w][k] isa CUDA.CuArray
                Test.@test Array(g[w][k]) ≈ h[w][k] rtol = 1e-12
            end
        end
        hc = BSR.blockstats((x = x, y = y), [8]; stats = (BSR.Cov(:x, :y), BSR.Corr(:x, :y)), backend = HOST)
        gc = BSR.blockstats((x = gx, y = gy), [8]; stats = (BSR.Cov(:x, :y), BSR.Corr(:x, :y)), backend = GPU)
        Test.@test Array(gc[(8, 8)].cov_x_y) ≈ hc[(8, 8)].cov_x_y rtol = 1e-12
        Test.@test Array(gc[(8, 8)].corr_x_y) ≈ hc[(8, 8)].corr_x_y rtol = 1e-12
    end

    Test.@testset "the workspace is device memory" begin
        gx = CUDA.CuArray(randn(256, 256))
        p = BSR.prepare(gx, [4, 8]; stats = (BSR.Mean(), BSR.Var()), backend = GPU)
        for k in p.plan.order
            Test.@test BSR._prototype(BSR.node_storage(p.workspace, k)) isa CUDA.CuArray
        end
        r = BSR.blockstats!(p, gx)
        Test.@test r[(4, 4)].mean isa CUDA.CuArray
        # a device request must not fall back to scalar indexing on the host
        CUDA.allowscalar(false)
        BSR.blockstats!(p, gx)
        CUDA.allowscalar(true)
    end

    Test.@testset "AutoBackend selects CUDA for device arrays" begin
        x = randn(64, 64)
        CUDA.allowscalar(false)
        r = BSR.blockstats(CUDA.CuArray(x), [8]; stats = (BSR.Mean(),))
        CUDA.allowscalar(true)
        Test.@test Array(r[(8, 8)].mean) ≈ BSR.blockstats(x, [8]; stats = (BSR.Mean(),), backend = HOST)[(8, 8)].mean
    end
end
