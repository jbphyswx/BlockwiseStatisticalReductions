# Weighted statistics, and dropping gaps in the data.
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using Random: Random

Random.seed!(6)
x = randn(64, 64, 20)

# Cell thickness varies with height: a per-axis factor, never materialized as a 3-D array.
dz = [fill(20.0, 5); fill(40.0, 5); fill(80.0, 10)]
r = BSR.blockstats(x, [(8, 8, 20)]; stats = (BSR.Mean(), BSR.Var()), weights = (nothing, nothing, dz))
println("thickness-weighted mean: ", r[(8, 8, 20)].mean[1, 1])

# The total weight is a statistic of its own.
rw = BSR.blockstats(x, [(8, 8, 20)]; stats = (m = BSR.Mean(), W = BSR.Component(BSR.Mean(), :W)),
                    weights = (nothing, nothing, dz))
println("total weight per tile:    ", rw[(8, 8, 20)].W[1, 1], "  (= 8 * 8 * sum(dz) = ", 64 * sum(dz), ")")

# Reliability weights use a different denominator from frequency weights.
w = rand(64, 64, 20) .+ 0.5
freq = BSR.blockstats(x, [(8, 8, 20)]; stats = (v = BSR.Var(; corrected = :frequency),), weights = w)
rel  = BSR.blockstats(x, [(8, 8, 20)]; stats = (v = BSR.Var(; corrected = :reliability),), weights = w)
println("frequency vs reliability variance: ", freq[(8, 8, 20)].v[1, 1], "  ", rel[(8, 8, 20)].v[1, 1])

# Gaps. The skip is per statistic: a hole in `x` does not remove that element from `Mean(:y)`.
xn = copy(x)
xn[3, 3, 1] = NaN
kept = BSR.blockstats(xn, [(8, 8, 20)]; stats = (n = BSR.Count(), m = BSR.Mean()), skipnan = true)
println("observations in the first tile: ", kept[(8, 8, 20)].n[1, 1], " of ", 8 * 8 * 20)
