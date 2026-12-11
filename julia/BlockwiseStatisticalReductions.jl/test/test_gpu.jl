using Test: Test
using Random: Random
using Statistics: Statistics
using KernelAbstractions: KernelAbstractions as KA
using JLArrays: JLArray
using GPUArraysCore: GPUArraysCore
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using ComputationalBackends: ComputationalBackends as CB

Random.seed!(41)
# Reaching into a device array one element at a time is a defect
GPUArraysCore.allowscalar(false)
const SERIAL_G = CB.SerialBackend()
# JLArray is a device array type whose storage, launches and adaptions behave like a GPU's without one.
const GPU = CB.GPUBackend(KA.get_backend(JLArray(zeros(1))))

Test.@testset "gpu" begin
    Test.@testset "kernels match serial" begin
        x = randn(48, 36); y = randn(48, 36)
        gx, gy = JLArray(x), JLArray(y)
        for (stats, hostf, devf) in (((BSR.Mean(), BSR.Var()), (x = x,), (x = gx,)),
                                     ((BSR.Mean(), BSR.Min(), BSR.Max()), (x = x,), (x = gx,)),
                                     ((BSR.Cov(:x, :y), BSR.Corr(:x, :y)), (x = x, y = y), (x = gx, y = gy)))
            for sizes in ((6, 6), (4, 9))
                w = BSR.tiled((48, 36), sizes, BSR.Truncate())
                C, _, _, _ = BSR.assemble(stats, keys(hostf), Float64, Float64)
                h = BSR.boxfold!(BSR.AccumulatorArray(C, x, BSR.shape(w)), hostf, w, SERIAL_G)
                g = BSR.boxfold!(BSR.AccumulatorArray(C, gx, BSR.shape(w)), devf, w, GPU)
                Test.@test BSR._prototype(g) isa JLArray
                Test.@test host_accumulators(h) == host_accumulators(g)
            end
        end
        # a window with explicit origins carries an index vector that has to travel with the data
        aw = (BSR.anchored(48, 7, [0, 10, 41]), BSR.anchored(36, 5, [0, 31]))
        C, _, _, _ = BSR.assemble((BSR.Mean(),), (:x,), Float64, Float64)
        h = BSR.boxfold!(BSR.AccumulatorArray(C, x, BSR.shape(aw)), (x = x,), aw, SERIAL_G)
        g = BSR.boxfold!(BSR.AccumulatorArray(C, gx, BSR.shape(aw)), (x = gx,), BSR._like(gx, aw), GPU)
        Test.@test host_accumulators(h) == host_accumulators(g)
        # coarsen, compose, scan and finalize
        fw = BSR.tiled((48, 36), (2, 2), BSR.Truncate())
        hf = BSR.boxfold!(BSR.AccumulatorArray(BSR.VarAcc{Float64}, x, BSR.shape(fw)), (x,), fw, SERIAL_G)
        gf = BSR.boxfold!(BSR.AccumulatorArray(BSR.VarAcc{Float64}, gx, BSR.shape(fw)), (gx,), fw, GPU)
        grid = BSR.tiled((24, 18), (2, 2), BSR.Truncate())
        hc = BSR.boxfold!(BSR.AccumulatorArray(BSR.VarAcc{Float64}, x, (12, 9)), hf, grid, SERIAL_G)
        gc = BSR.boxfold!(BSR.AccumulatorArray(BSR.VarAcc{Float64}, gx, (12, 9)), gf, grid, GPU)
        Test.@test host_accumulators(hc) == host_accumulators(gc)
        hp = BSR.compose!(BSR.AccumulatorArray(BSR.VarAcc{Float64}, x, (20, 18)), hf, hf, 1, 1:20, 5:24, SERIAL_G)
        gp = BSR.compose!(BSR.AccumulatorArray(BSR.VarAcc{Float64}, gx, (20, 18)), gf, gf, 1,
                          BSR._like(gx, collect(1:20)), BSR._like(gx, collect(5:24)), GPU)
        Test.@test host_accumulators(hp) == host_accumulators(gp)
        scr = BSR.ScanScratch(BSR.VarAcc{Float64}, 4)
        hs = BSR.scan!(BSR.AccumulatorArray(BSR.VarAcc{Float64}, x, (21, 18)), hf, 1, 4, false, scr, SERIAL_G)
        gs = BSR.scan!(BSR.AccumulatorArray(BSR.VarAcc{Float64}, gx, (21, 18)), gf, 1, 4, false, scr, GPU)
        Test.@test values_of(hs, BSR.Var()) ≈ values_of(Adapt.adapt(Array, gs), BSR.Var()) rtol = 1e-12
        hd = Array{Float64}(undef, size(hf)); gd = JLArray(Array{Float64}(undef, size(gf)))
        BSR.finalize!(hd, hf, BSR.Var(), SERIAL_G)
        BSR.finalize!(gd, gf, BSR.Var(), (0.0,), GPU)
        Test.@test hd == collect(gd)
    end

    Test.@testset "whole requests stay on the device" begin
        x = JLArray(randn(96, 72))
        r = BSR.blockstats(x, [4, 8]; stats = (BSR.Mean(), BSR.Var()), backend = GPU)
        Test.@test typeof(r[(4, 4)].mean) === typeof(x)          # results are device arrays, never copied back
        h = BSR.blockstats(collect(x), [4, 8]; stats = (BSR.Mean(), BSR.Var()), backend = SERIAL_G)
        for w in BSR.windows(r), k in keys(r[w])
            Test.@test collect(r[w][k]) ≈ h[w][k] rtol = 1e-12
        end
        Test.@test collect(r[(8, 8)].mean) ≈ brute(Statistics.mean, collect(x), BSR.windows(r)[2])
        # a prepared device request repeats without copying to the host
        p = BSR.prepare(x, [4, 8]; stats = (BSR.Mean(),), backend = GPU)
        BSR.blockstats!(p, x)
        Test.@test typeof(BSR.blockstats!(p, x)[(4, 4)].mean) === typeof(x)
    end

    Test.@testset "AutoBackend runs device data on its device" begin
        x = randn(32, 24)
        r = BSR.blockstats(JLArray(x), [4]; stats = (BSR.Mean(),))
        Test.@test collect(r[(4, 4)].mean) ≈ brute(Statistics.mean, x, BSR.windows(r)[1])
    end

    Test.@testset "the planner composes dense targets on a device" begin
        targets = BSR.resolve(BSR.ScaleSet(BSR.Sizes([3, 4, 5]); placement = BSR.Dense()), (128, 128))
        p = BSR.plan((128, 128), targets; backend = GPU)
        BSR.check(p)
        Test.@test !any(h -> h isa BSR.Scan, p.how)
        Test.@test length(p.outputs) == length(targets)
    end
end
