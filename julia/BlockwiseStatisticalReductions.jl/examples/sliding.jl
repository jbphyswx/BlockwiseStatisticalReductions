# Overlapping and anchored windows: the same machinery as tiles.
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using Random: Random

Random.seed!(3)
x = randn(128, 128)

# 16×16 windows every 4 cells.
sliding = BSR.blockstats(x, BSR.ScaleSet(BSR.Sizes([16]); placement = BSR.Stride(4)); stats = (BSR.Mean(), BSR.Var()))
println("sliding 16×16 stride 4: ", size(sliding[(16, 16)].mean))

# Every dense window size 2…8 at once. The planner builds a doubling chain and composes.
dense = BSR.blockstats(x, BSR.ScaleSet(BSR.Every(; min = 2, max = 8); placement = BSR.Dense()); stats = (BSR.Mean(),))
println("dense sizes: ", BSR.scales(dense))

# Windows at hand-picked anchors, and windows spread evenly across the axis.
anchored = BSR.blockstats(x, BSR.ScaleSet(BSR.Sizes([32]); placement = BSR.Anchors([0, 20, 50, 96])); stats = (BSR.Mean(),))
println("anchored origins: ", BSR.geometry(anchored, (32, 32)).origins[1])

spread = BSR.blockstats(x, BSR.ScaleSet(BSR.Sizes([32]); placement = BSR.Spread(4)); stats = (BSR.Mean(),))
println("spread origins:   ", BSR.geometry(spread, (32, 32)).origins[1])
