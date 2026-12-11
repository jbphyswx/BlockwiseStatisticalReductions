using Test: Test
using Random: Random
using Statistics: Statistics
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR

Random.seed!(1)

const ALL_ACCS = (
    BSR.CountAcc, BSR.SumAcc{Float64}, BSR.MeanAcc{Float64}, BSR.VarAcc{Float64}, BSR.CentralMomentsAcc{Float64},
    BSR.RawMomentsAcc{4,Float64}, BSR.MinAcc{Float64}, BSR.MaxAcc{Float32}, BSR.ExtremaAcc{Float64},
    BSR.ProductSumAcc{Float64}, BSR.CovAcc{Float64}, BSR.CorrAcc{Float64},
    BSR.CoMomentAcc{3,BSR.ncomoments(3),Float64}, BSR.CoMomentAcc{4,BSR.ncomoments(4),Float64},
    BSR.Composite{Tuple{BSR.VarAcc{Float64},BSR.MinAcc{Float64},BSR.CovAcc{Float64}},((1,), (1,), (1, 2))},
)

samples_for(::Type{A}) where {A} =
    (k = BSR.arity(A); k == 1 ? randn(64) : [ntuple(_ -> randn(), k) for _ in 1:64])

write_bytes(aa, a) = @allocated setindex!(aa, a, 1)

# BigFloat reference of the population moments of `x` (and cross moment with `y`).
function reference(x::AbstractVector, y::AbstractVector = x)
    bx, by = BigFloat.(x), BigFloat.(y)
    n = length(x)
    mx, my = sum(bx) / n, sum(by) / n
    dx, dy = bx .- mx, by .- my
    return (n = n, mean = mx, M2 = sum(dx .^ 2), M3 = sum(dx .^ 3), M4 = sum(dx .^ 4), C = sum(dx .* dy), mean2 = my, M2y = sum(dy .^ 2))
end

tree_fold(::Type{A}, xs) where {A} = length(xs) == 1 ? BSR.lift(A, xs[1]) :
    merge(tree_fold(A, xs[1:end÷2]), tree_fold(A, xs[end÷2+1:end]))
tree_fold_accs(parts) = length(parts) == 1 ? parts[1] :
    merge(tree_fold_accs(parts[1:end÷2]), tree_fold_accs(parts[end÷2+1:end]))

Test.@testset "statistics algebra" begin
    Test.@testset "monoid laws" begin
        for A in ALL_ACCS
            Test.@test BSR.check_monoid(A; samples = samples_for(A))
        end
    end

    # Exact (BigFloat-rounded) partial accumulators of `xs` (and `ys`) over consecutive tiles of `w`.
    function exact_tiles(::Type{A}, xs, ys, w) where {A}
        parts = A[]
        for lo in 1:w:length(xs)
            r = reference(xs[lo:min(lo + w - 1, end)], ys[lo:min(lo + w - 1, end)])
            f = Float64
            push!(parts, A === BSR.VarAcc{Float64} ? BSR.VarAcc(r.n, f(r.mean), f(r.M2)) :
                         A === BSR.CentralMomentsAcc{Float64} ? BSR.CentralMomentsAcc(r.n, f(r.mean), f(r.M2), f(r.M3), f(r.M4)) :
                         A === BSR.CovAcc{Float64} ? BSR.CovAcc(r.n, f(r.mean), f(r.mean2), f(r.C)) :
                         BSR.CorrAcc(r.n, f(r.mean), f(r.mean2), f(r.M2), f(r.M2y), f(r.C)))
        end
        return parts
    end

    # Accuracy limit of hierarchical merging: means are stored in Float64, so second moments carry a
    # relative error of order ulp(|mean|)/scale (1e-16·1e4/1e-3 ≈ 1e-9 at offset 1e4; ≈ 1e-5 at 1e8).
    Test.@testset "accuracy vs BigFloat" begin
        n = 20_000
        for (offset, rtol) in ((0.0, 1e-12), (1e4, 1e-8), (1e8, 1e-4))
            zx = randn(n)
            x = offset .+ 1e-3 .* zx
            y = offset .+ 1e-3 .* (0.8 .* zx .+ 0.6 .* randn(n))
            ref = reference(x, y)
            obs = collect(zip(x, y))
            for A in (BSR.VarAcc{Float64}, BSR.CentralMomentsAcc{Float64})
                for acc in (foldl(merge, (BSR.lift(A, (xi,)) for xi in x)), tree_fold(A, [(xi,) for xi in x]))
                    Test.@test acc.n == n
                    Test.@test acc.mean ≈ Float64(ref.mean) atol = 100 * eps(max(1.0, offset))
                    Test.@test acc.M2 ≈ Float64(ref.M2) rtol = rtol
                    if A === BSR.CentralMomentsAcc{Float64}
                        Test.@test acc.M3 ≈ Float64(ref.M3) atol = rtol * Float64(ref.M2)^1.5 / sqrt(n)
                        Test.@test acc.M4 ≈ Float64(ref.M4) rtol = 10rtol
                    end
                end
            end
            for A in (BSR.CovAcc{Float64}, BSR.CorrAcc{Float64})
                for acc in (foldl(merge, (BSR.lift(A, o) for o in obs)), tree_fold(A, obs))
                    Test.@test acc.mean1 ≈ Float64(ref.mean) atol = 100 * eps(max(1.0, offset))
                    Test.@test acc.C ≈ Float64(ref.C) rtol = rtol
                end
            end
            # Merging exact tile partials (what the planner does after a two-pass base tile).
            for A in (BSR.VarAcc{Float64}, BSR.CentralMomentsAcc{Float64}, BSR.CovAcc{Float64}, BSR.CorrAcc{Float64})
                parts = exact_tiles(A, x, y, 64)
                for acc in (foldl(merge, parts), BSR.combine(A, parts), tree_fold_accs(parts))
                    Test.@test acc.n == n
                    if A === BSR.CovAcc{Float64} || A === BSR.CorrAcc{Float64}
                        Test.@test acc.C ≈ Float64(ref.C) rtol = rtol
                    else
                        Test.@test acc.M2 ≈ Float64(ref.M2) rtol = rtol
                    end
                    A === BSR.CentralMomentsAcc{Float64} && Test.@test acc.M4 ≈ Float64(ref.M4) rtol = 10rtol
                    A === BSR.CorrAcc{Float64} && Test.@test BSR.finalize(BSR.Corr(), acc, Float64) ≈ Float64(ref.C / sqrt(ref.M2 * ref.M2y)) rtol = rtol
                end
            end
        end
    end

    Test.@testset "central co-moments" begin
        n = 4000
        x = randn(n) .* 2 .+ 5
        y = 0.7 .* x .+ randn(n)
        z = randn(n) .- 0.3 .* y
        cols = (BigFloat.(x), BigFloat.(y), BigFloat.(z))
        mus = map(c -> sum(c) / n, cols)
        # Exact ⟨∏(xₖ - x̄ₖ)⟩ over the given slots.
        want(slots) = sum(prod(cols[k][i] - mus[k] for k in slots) for i in 1:n) / n

        for slots in ((1, 2, 3), (1, 1, 2), (1, 2, 2), (1, 1, 1), (1, 1, 2, 3), (1, 2, 3, 3))
            A = BSR.CoMomentAcc{length(slots),BSR.ncomoments(length(slots)),Float64}
            obs = [ntuple(j -> (x, y, z)[slots[j]][i], length(slots)) for i in 1:n]
            tag = BSR.CoMoment(slots)
            for acc in (foldl(merge, (BSR.lift(A, o) for o in obs)), tree_fold(A, obs),
                        BSR.combine(A, [foldl(merge, (BSR.lift(A, obs[i]) for i in lo:min(lo + 199, n)))
                                        for lo in 1:200:n]))
                Test.@test acc.n == n
                Test.@test BSR.finalize(tag, acc, Float64) ≈ Float64(want(slots)) rtol = 1e-9
            end
        end

        # A single field repeated is a central moment.
        A3 = BSR.CoMomentAcc{3,BSR.ncomoments(3),Float64}
        cube = foldl(merge, (BSR.lift(A3, (xi, xi, xi)) for xi in x))
        cm = foldl(merge, (BSR.lift(BSR.CentralMomentsAcc{Float64}, (xi,)) for xi in x))
        Test.@test BSR.finalize(BSR.CoMoment((1,), (3,)), cube, Float64) ≈
                   BSR.finalize(BSR.CentralMoments(3), cm, NTuple{2,Float64})[2]
        # Its pairwise sub-moments are the variances and covariances of the slots.
        abc = foldl(merge, (BSR.lift(A3, o) for o in zip(x, y, z)))
        pairs = BSR.comoment_subsets(3)
        for (i, s) in enumerate(pairs)
            length(s) == 2 || continue
            Test.@test abc.M[i] / n ≈ Float64(want((s[1], s[2]))) rtol = 1e-9
        end

        # Accumulating the data centred, as a shifted request does: the co-moment is unchanged and
        # `unshift` puts the offset back into the means.
        s = 1e3
        centred = foldl(merge, (BSR.lift(A3, (xi - s, yi, zi)) for (xi, yi, zi) in zip(x, y, z)))
        Test.@test BSR.unshift(centred, (s, 0.0, 0.0)).means[1] ≈ abc.means[1] atol = 1e-9
        Test.@test BSR.finalize(BSR.CoMoment((1, 2, 3)), centred, Float64) ≈
                   BSR.finalize(BSR.CoMoment((1, 2, 3)), abc, Float64) rtol = 1e-7
    end

    Test.@testset "k-ary merge equals pairwise merge" begin
        for A in (BSR.MeanAcc{Float64}, BSR.VarAcc{Float64}, BSR.CovAcc{Float64}, BSR.SumAcc{Float64}, BSR.CountAcc,
                  BSR.Composite{Tuple{BSR.VarAcc{Float64},BSR.CovAcc{Float64}},((1,), (1, 2))})
            parts = [foldl(merge, (BSR.lift(A, BSR.arity(A) == 1 ? (x,) : (x, 2x + randn())) for x in randn(k) .+ 1e3)) for k in (3, 17, 1, 40, 8)]
            kary = BSR.combine(A, parts)
            pair = foldl(merge, parts)
            Test.@test BSR._approx(kary, pair, 1e-13 * 1e3, 1e-13)
            Test.@test BSR.combine(A, BSR.AbstractAccumulator[]) == BSR.neutral(A)
        end
    end

    Test.@testset "finalize values vs Statistics" begin
        x = randn(500) .* 3 .+ 7
        cm = foldl(merge, (BSR.lift(BSR.CentralMomentsAcc{Float64}, (xi,)) for xi in x))
        dx = x .- Statistics.mean(x)
        Test.@test collect(BSR.finalize(BSR.CentralMoments(4), cm, NTuple{3,Float64})) ≈ [Statistics.mean(dx .^ k) for k in 2:4]
        Test.@test BSR.finalize(BSR.Kurtosis(; excess = false), cm, Float64) ≈ Statistics.mean(dx .^ 4) / Statistics.mean(dx .^ 2)^2
        e = foldl(merge, (BSR.lift(BSR.ExtremaAcc{Float64}, (xi,)) for xi in x))
        Test.@test BSR.finalize(BSR.Extrema(), e, Tuple{Float64,Float64}) == extrema(x)
    end

    Test.@testset "assemble keeps one member per binding when one subsumes the rest" begin
        C, _, _, _ = BSR.assemble((BSR.Count(), BSR.Sum(), BSR.Mean(), BSR.Var()), (:x,), Float32, Float64)
        Test.@test C === BSR.Composite{Tuple{BSR.VarAcc{Float64}},((1,),)}
        stats = (BSR.Var(:u), BSR.Cov(:u, :w), BSR.Mean(:w), BSR.ProductMean(:u, :w), BSR.Count(:u))
        C, _, _, _ = BSR.assemble(stats, (:u, :w), Float32, Float64)
        Test.@test C === BSR.Composite{Tuple{BSR.VarAcc{Float64},BSR.CovAcc{Float64},BSR.MeanAcc{Float64}},((1,), (1, 2), (2,))}
    end

    Test.@testset "a cell write allocates nothing" begin
        for A in ALL_ACCS, uniform in ((;), (n = 4,))
            store = BSR.AccumulatorArray(A, zeros(1), (2,); uniform = uniform)
            a = BSR.neutral(A)
            write_bytes(store, a)
            Test.@test write_bytes(store, a) == 0
        end
    end
end
