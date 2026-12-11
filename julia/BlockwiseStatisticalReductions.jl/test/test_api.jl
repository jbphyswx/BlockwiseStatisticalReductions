using Test: Test
using Random: Random
using Statistics: Statistics
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using ComputationalBackends: ComputationalBackends as CB

Random.seed!(21)

Test.@testset "api" begin
    Test.@testset "one field, every builtin, against brute force" begin
        for (shape, scales) in (((60,), [4, 5]), ((48, 36), [4, 6]), ((24, 18, 10), [(4, 3, 2), (8, 9, 5)]))
            x = randn(shape...)
            r = BSR.blockstats(x, scales; stats = (BSR.Count(), BSR.Sum(), BSR.Mean(), BSR.Var(), BSR.Std(),
                                                   BSR.Min(), BSR.Max(), BSR.Moments(2), BSR.Skewness()))
            for w in BSR.windows(r)
                nt = r[w]
                Test.@test nt.count == round.(Int, brute(length, x, w))
                Test.@test nt.sum ≈ brute(sum, x, w)
                Test.@test nt.mean ≈ brute(Statistics.mean, x, w)
                Test.@test nt.var ≈ brute(Statistics.var, x, w)
                Test.@test nt.std ≈ brute(Statistics.std, x, w)
                Test.@test nt.min ≈ brute(minimum, x, w)
                Test.@test nt.max ≈ brute(maximum, x, w)
                Test.@test map(t -> t[2], nt.moments2) ≈ brute(v -> Statistics.mean(v .^ 2), x, w)
                Test.@test nt.skewness ≈ brute(v -> (d = v .- Statistics.mean(v); Statistics.mean(d .^ 3) / Statistics.mean(d .^ 2)^1.5), x, w)
            end
        end
    end

    Test.@testset "edge policies and non-divisible extents" begin
        x = randn(50, 27)
        for edge in (BSR.Truncate(), BSR.Partial(), BSR.Centered())
            r = BSR.blockstats(x, [8]; stats = (BSR.Mean(), BSR.Count()), edge = edge)
            w = BSR.windows(r)[1]
            Test.@test r[w].mean ≈ brute(Statistics.mean, x, w)
            Test.@test r[w].count == round.(Int, brute(length, x, w))
        end
        # Truncate drops the tail; Partial keeps it
        rt = BSR.blockstats(x, [8]; stats = (BSR.Count(),), edge = BSR.Truncate())
        rp = BSR.blockstats(x, [8]; stats = (BSR.Count(),), edge = BSR.Partial())
        Test.@test size(rt[(8, 8)].count) == (6, 3)
        Test.@test size(rp[(8, 8)].count) == (7, 4)
        # a ScaleSet's own edge policy reaches the request
        rs = BSR.blockstats(x, BSR.ScaleSet(BSR.Sizes([8]); edge = BSR.Partial()); stats = (BSR.Count(),))
        Test.@test size(rs[(8, 8)].count) == (7, 4)
    end

    Test.@testset "several fields in one pass" begin
        u = randn(40, 40); v = randn(40, 40)
        r = BSR.blockstats((u = u, v = v), [8, 10];
                           stats = (BSR.Mean(:u), BSR.Var(:u), BSR.Mean(:v), BSR.Cov(:u, :v), BSR.Corr(:u, :v), BSR.ProductMean(:u, :v)))
        for w in BSR.windows(r)
            nt = r[w]
            Test.@test nt.mean_u ≈ brute(Statistics.mean, u, w)
            Test.@test nt.mean_v ≈ brute(Statistics.mean, v, w)
            Test.@test nt.var_u ≈ brute(Statistics.var, u, w)
            Test.@test nt.cov_u_v ≈ brute2(Statistics.cov, u, v, w)
            Test.@test nt.corr_u_v ≈ brute2(Statistics.cor, u, v, w)
            Test.@test nt.product_mean_u_v ≈ brute2((a, b) -> Statistics.mean(a .* b), u, v, w)
        end
        # positional binding on a plain tuple of fields
        rp = BSR.blockstats((u, v), [8]; stats = (BSR.Cov(1, 2),))
        Test.@test rp[(8, 8)].cov ≈ brute2(Statistics.cov, u, v, BSR.windows(rp)[1])
    end

    Test.@testset "a field's position in the container does not matter" begin
        # Visibly different fields, so reading the wrong one cannot look right by accident.
        f = (a = 1 .+ 0.01 .* randn(8, 6), b = 2 .+ 0.01 .* randn(8, 6),
             c = 3 .+ 0.01 .* randn(8, 6), d = 4 .+ 0.01 .* randn(8, 6))
        t = (2, 2)
        win = only(BSR.windows(BSR.blockstats(f, [t]; stats = (BSR.Mean(:a),))))
        for k in keys(f)
            r = BSR.blockstats(f, [t]; stats = (m = BSR.Mean(k),))
            Test.@test r[t].m ≈ brute(Statistics.mean, f[k], win)
        end
        # Bound sets that do not begin at the first field, and that skip fields.
        r = BSR.blockstats(f, [t]; stats = (mc = BSR.Mean(:c), md = BSR.Mean(:d)))
        Test.@test r[t].mc ≈ brute(Statistics.mean, f.c, win)
        Test.@test r[t].md ≈ brute(Statistics.mean, f.d, win)
        r = BSR.blockstats(f, [t]; stats = (n = BSR.Count(), cv = BSR.Cov(:c, :d)))
        Test.@test r[t].cv ≈ brute2(Statistics.cov, f.c, f.d, win)
        # Binding order is the tag's, not the container's.
        Test.@test BSR.blockstats(f, [t]; stats = (cv = BSR.Cov(:d, :b),))[t].cv ≈
                   brute2(Statistics.cov, f.d, f.b, win)
        # An unused extra field changes nothing.
        five = (f..., spare = randn(8, 6))
        Test.@test BSR.blockstats(five, [t]; stats = (m = BSR.Mean(:c),))[t].m ==
                   BSR.blockstats(f, [t]; stats = (m = BSR.Mean(:c),))[t].m
        # The shift and the weight field line up with the bound fields, not the container's.
        w = rand(8, 6) .+ 0.5
        rw = BSR.blockstats(f, [t]; stats = (m = BSR.Mean(:d),), weights = w, backend = CB.SerialBackend())
        Test.@test rw[t].m ≈ brute2((v, o) -> sum(o .* v) / sum(o), f.d, w, win)
        off = map(x -> Float32.(x), merge(f, (d = f.d .+ 1e7,)))
        rs = BSR.blockstats(off, [t]; stats = (md = BSR.Mean(:d), mb = BSR.Mean(:b)))
        Test.@test rs[t].md ≈ brute(Statistics.mean, off.d, win) rtol = 1e-5
        Test.@test rs[t].mb ≈ brute(Statistics.mean, off.b, win) rtol = 1e-5
    end

    Test.@testset "central co-moments over several fields" begin
        u = randn(32, 24); v = randn(32, 24) .* 2; w = randn(32, 24) .- 1
        r = BSR.blockstats((u = u, v = v, w = w), [(8, 8), (8, 12)];
                           stats = (uvw = BSR.CoMoment((:u, :v, :w)), u2v = BSR.CoMoment((:u, :v), (2, 1)),
                                    m = BSR.Mean(:u), c = BSR.Cov(:u, :v)))
        # ⟨∏(x - x̄)⟩ over the cells of each window, from the brute-force helper.
        centred(cols...) = Statistics.mean(reduce((a, b) -> a .* b, (c .- Statistics.mean(c) for c in cols)))
        for win in BSR.windows(r)
            Test.@test r[win].uvw ≈ brute3(centred, u, v, w, win)
            Test.@test r[win].u2v ≈ brute3((a, b, _) -> centred(a, a, b), u, v, w, win)
            Test.@test r[win].c ≈ brute2(Statistics.cov, u, v, win)
        end
        # One base pass covers the three-field moment alongside everything else.
        p = BSR.prepare((u = u, v = v, w = w), [(8, 8)];
                        stats = (uvw = BSR.CoMoment((:u, :v, :w)), m = BSR.Mean(:u)), backend = CB.SerialBackend())
        BSR.blockstats!(p, (u = u, v = v, w = w))
        Test.@test length(BSR.base_nodes(p.plan)) == 1
        Test.@test measure(p, (u = u, v = v, w = w)) == 0
    end

    Test.@testset "raw numerators through Component" begin
        x = randn(32, 32); y = randn(32, 32)
        r = BSR.blockstats((x = x, y = y), [8];
                           stats = (BSR.Component(BSR.Var(:x), :M2), BSR.Component(BSR.Cov(:x, :y), :C), BSR.Count(:x)))
        w = BSR.windows(r)[1]
        Test.@test r[w].M2_x ≈ brute(v -> sum(abs2, v .- Statistics.mean(v)), x, w)
        Test.@test r[w].C_x_y ≈ brute2((a, b) -> sum((a .- Statistics.mean(a)) .* (b .- Statistics.mean(b))), x, y, w)
    end

    Test.@testset "scale specifications reach the API" begin
        x = randn(120, 96)
        # every generator's lower bound defaults to 1, so the identity window is included unless excluded
        r = BSR.blockstats(x, BSR.ScaleSet(BSR.Smooth((2, 3); max = 24)); stats = (BSR.Mean(),))
        Test.@test Set(first.(BSR.scales(r))) == Set([1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24])
        for w in BSR.windows(r)
            Test.@test r[w].mean ≈ brute(Statistics.mean, x, w)
        end
        # overlapping windows go through the same entry point
        rs = BSR.blockstats(x, BSR.ScaleSet(BSR.Sizes([8, 12]); placement = BSR.Stride(4)); stats = (BSR.Mean(), BSR.Var()))
        for w in BSR.windows(rs)
            Test.@test rs[w].mean ≈ brute(Statistics.mean, x, w)
            Test.@test rs[w].var ≈ brute(Statistics.var, x, w)
        end
        rd = BSR.blockstats(x, BSR.ScaleSet(BSR.Sizes([4, 5, 6]); placement = BSR.Dense()); stats = (BSR.Mean(),))
        Test.@test size(rd[(5, 5)].mean) == (116, 92)
        Test.@test rd[(5, 5)].mean ≈ brute(Statistics.mean, x, BSR.windows(rd)[2])
    end

    Test.@testset "narrow and integer inputs" begin
        x = randn(Float32, 32, 32)
        r = BSR.blockstats(x, [8]; stats = (BSR.Mean(),))
        Test.@test r[(8, 8)].mean ≈ Float32.(brute(Statistics.mean, Float64.(x), BSR.windows(r)[1])) rtol = 1e-5
        xi = rand(1:9, 40, 40)
        ri = BSR.blockstats(xi, [8]; stats = (BSR.Mean(), BSR.Sum()))
        Test.@test ri[(8, 8)].mean ≈ brute(Statistics.mean, xi, BSR.windows(ri)[1])
        Test.@test ri[(8, 8)].sum == brute(sum, xi, BSR.windows(ri)[1])
    end

    Test.@testset "prepared handle: reuse and zero allocation" begin
        x = randn(64, 64)
        p = BSR.prepare(x, [4, 8]; stats = (BSR.Mean(), BSR.Var()), backend = CB.SerialBackend())
        r1 = BSR.blockstats!(p, x)
        Test.@test r1[(4, 4)].mean ≈ brute(Statistics.mean, x, BSR.windows(r1)[1])
        Test.@test (@allocated BSR.blockstats!(p, x)) == 0
        # new data flows through the same handle
        r2 = BSR.blockstats!(p, fill(2.0, 64, 64))
        Test.@test all(≈(2.0), r2[(8, 8)].mean) && all(≈(0.0; atol = 1e-12), r2[(8, 8)].var)
        pm = BSR.prepare((a = x, b = x), [8]; stats = (BSR.Cov(:a, :b),), backend = CB.SerialBackend())
        BSR.blockstats!(pm, (a = x, b = x))
        Test.@test (@allocated BSR.blockstats!(pm, (a = x, b = x))) == 0
    end

    Test.@testset "results container" begin
        x = randn(64, 48)
        r = BSR.blockstats(x, [4, 8, 16]; stats = (BSR.Mean(),))
        Test.@test BSR.shapes(r) == [(16, 12), (8, 6), (4, 3)]
        Test.@test r[(8, 8)] === r[2] === r[BSR.windows(r)[2]]
        g = BSR.geometry(r, (8, 8))
        Test.@test g.window == BSR.windows(r)[2]
        Test.@test g.origins[1] == 0:8:56 && g.ranges[1][2] == 9:16
    end

    Test.@testset "shifted accumulation stays at the accumulation eltype's epsilon" begin
        # A large mean with a small spread is the case that breaks narrow accumulation: every difference
        # the moment kernels take cancels. Shifting removes the offset, so the error stops depending on it.
        w = BSR.tiled((128, 128), (8, 8), BSR.Truncate())
        for offset in (0.0, 1e2, 1e4)
            x = Float32.(offset .+ 1e-3 .* randn(128, 128))
            ref = Array{Float64}(undef, BSR.shape(w))
            for I in CartesianIndices(ref)
                v = BigFloat.(vec(x[BSR.window_range(w[1], I[1]), BSR.window_range(w[2], I[2])]))
                m = sum(v) / length(v)
                ref[I] = Float64(sum((v .- m) .^ 2) / (length(v) - 1))
            end
            err(r) = maximum(abs.(r[(8, 8)].var .- ref) ./ ref)
            shifted = BSR.blockstats(x, [8]; stats = (BSR.Var(),), out_eltype = Float64)
            Test.@test err(shifted) < 1e-6                       # at Float32's epsilon, whatever the offset
            plain = BSR.blockstats(x, [8]; stats = (BSR.Var(),), shift = false, acc_eltype = Float32, out_eltype = Float64)
            offset >= 1e4 && Test.@test err(plain) > 1e-3        # unshifted Float32 degrades with the offset
        end
        # shifting does not change what is reported, for either eltype
        x = randn(Float32, 64, 64); y = randn(Float32, 64, 64)
        a = BSR.blockstats((x = x, y = y), [8]; stats = (BSR.Mean(:x), BSR.Var(:x), BSR.Min(:x), BSR.Cov(:x, :y)), out_eltype = Float64)
        b = BSR.blockstats((x = x, y = y), [8]; stats = (BSR.Mean(:x), BSR.Var(:x), BSR.Min(:x), BSR.Cov(:x, :y)),
                           shift = false, acc_eltype = Float64, out_eltype = Float64)
        Test.@test a[(8, 8)].mean_x ≈ b[(8, 8)].mean_x rtol = 1e-6
        Test.@test a[(8, 8)].var_x ≈ b[(8, 8)].var_x rtol = 1e-5
        Test.@test a[(8, 8)].min_x == b[(8, 8)].min_x            # exact: the shift cancels
        Test.@test a[(8, 8)].cov_x_y ≈ b[(8, 8)].cov_x_y rtol = 1e-5
        # a prepared request re-centres on each new input
        p = BSR.prepare(randn(Float32, 64, 64), [8]; stats = (BSR.Var(),), out_eltype = Float64, backend = CB.SerialBackend())
        BSR.blockstats!(p, randn(Float32, 64, 64))
        far = Float32.(1e4 .+ 1e-3 .* randn(64, 64))
        r = BSR.blockstats!(p, far)
        Test.@test r[(8, 8)].var ≈ brute(Statistics.var, Float64.(far), BSR.windows(r)[1]) rtol = 1e-5
        Test.@test measure(p, far) == 0
        # a pinned shift stays where it was put
        pp = BSR.prepare(far, [8]; stats = (BSR.Var(),), shift = 1.0f4, out_eltype = Float64, backend = CB.SerialBackend())
        rp = BSR.blockstats!(pp, far)
        Test.@test BSR.shifts(pp) == (1.0f4,)
        Test.@test rp[(8, 8)].var ≈ brute(Statistics.var, Float64.(far), BSR.windows(rp)[1]) rtol = 1e-5
    end
end
