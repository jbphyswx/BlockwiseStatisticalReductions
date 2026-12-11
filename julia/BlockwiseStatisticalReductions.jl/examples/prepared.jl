# One plan, many inputs. `prepare` does everything that depends only on the request.
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using ComputationalBackends: ComputationalBackends as CB
using Random: Random

Random.seed!(4)
p = BSR.prepare(zeros(256, 256), [4, 8, 16]; stats = (BSR.Mean(), BSR.Var()), backend = CB.SerialBackend())

# The steady state allocates nothing at all.
x = randn(256, 256)
BSR.blockstats!(p, x)
println("bytes allocated per call: ", @allocated BSR.blockstats!(p, x))

# The result aliases the handle and is overwritten by the next call — copy what you need.
means = Float64[]
for _ in 1:5
    r = BSR.blockstats!(p, randn(256, 256))
    push!(means, sum(r[(16, 16)].mean))
end
println("five inputs through one plan: ", round.(means; digits = 3))
