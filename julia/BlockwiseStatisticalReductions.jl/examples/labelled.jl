# Axis names, physical coordinates, and window sizes given in physical units.
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using Random: Random

Random.seed!(5)
x = randn(64, 64, 20)

# 500 m horizontal cells, and a vertical axis whose cells grow with height.
z_edges = cumsum([0.0; fill(20.0, 5); fill(40.0, 5); fill(80.0, 10)])
sp = (BSR.Regular(500.0), BSR.Regular(500.0), BSR.Edges(z_edges))
names = (:x, :y, :z)

# Horizontal windows of at most 4 km, the vertical axis left alone.
spec = BSR.ScaleSet((x = BSR.Dyadic(; max = BSR.Length(4000.0)), y = BSR.Dyadic(; max = BSR.Length(4000.0))))
r = BSR.blockstats(x, spec; stats = (BSR.Mean(), BSR.Var()), dimnames = names, spacing = sp)

println("sizes: ", BSR.scales(r))
w = first(BSR.windows(r))
g = BSR.geometry(r, w)
println("axis names:            ", g.names)
println("first x-cell bounds:   ", g.bounds[1][1])
println("first z-cell bounds:   ", g.bounds[3][1], "  (native, since z is unreduced)")

# A vertical coarsening whose output cells span the sum of the native cells they cover.
rv = BSR.blockstats(x, [(1, 1, 4)]; stats = (BSR.Mean(),), dimnames = names, spacing = sp)
println("z bounds after 4× coarsening: ", BSR.geometry(rv, (1, 1, 4)).bounds[3])
