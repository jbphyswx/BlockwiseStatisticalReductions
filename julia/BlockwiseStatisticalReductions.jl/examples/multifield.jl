# Two fields, their variances and their covariance — one pass, not three.
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using Random: Random
using Statistics: Statistics

Random.seed!(2)
u = randn(256, 256)
w = 0.5 .* u .+ 0.5 .* randn(256, 256)

r = BSR.blockstats((u = u, w = w), [8, 16];
                   stats = (var_u = BSR.Var(:u), var_w = BSR.Var(:w), flux = BSR.Cov(:u, :w),
                            n = BSR.Count(), corr = BSR.Corr(:u, :w)))

nt = r[(8, 8)]
println("statistics: ", BSR.statnames(r))
println("mean correlation over 8×8 tiles: ", Statistics.mean(nt.corr))
println()

# The raw numerators, for results that will be merged again outside this package.
raw = BSR.blockstats((u = u, w = w), [8];
                     stats = (M2_u = BSR.Component(BSR.Var(:u), :M2), C = BSR.Component(BSR.Cov(:u, :w), :C),
                              n = BSR.Count()))
println("M2 and C are sums, not averages: ", raw[(8, 8)].M2_u[1, 1], "  ", raw[(8, 8)].C[1, 1])
