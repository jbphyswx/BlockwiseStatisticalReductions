# The same request on several backends.
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using ComputationalBackends: ComputationalBackends as CB
using OhMyThreads: OhMyThreads
using Random: Random

Random.seed!(7)
x = randn(512, 512)
stats = (BSR.Mean(), BSR.Var())

serial = BSR.blockstats(x, [8, 16]; stats = stats, backend = CB.SerialBackend())
threaded = BSR.blockstats(x, [8, 16]; stats = stats, backend = CB.ThreadedBackend())

println("threads available: ", Threads.nthreads())
println("threaded matches serial exactly: ", threaded[(8, 8)].var == serial[(8, 8)].var)

# `AutoBackend` is the default and picks for you: the device of device arrays (`blockstats(CuArray(x), …)`
# with `using KernelAbstractions` runs on that GPU), threads when more than one is available, else serial.
auto = BSR.blockstats(x, [8]; stats = stats)
println("auto agrees: ", auto[(8, 8)].mean ≈ serial[(8, 8)].mean)
