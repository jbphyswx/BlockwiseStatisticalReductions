# A tensor split across worker processes. Run as-is; it starts its own workers.
using Distributed: Distributed

Distributed.nworkers() == 1 && Distributed.addprocs(2; exeflags = `--project=$(Base.active_project())`)
Distributed.@everywhere using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions

using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using ComputationalBackends: ComputationalBackends as CB
using Random: Random

Random.seed!(8)
x = randn(128, 128, 64)

# The owner holds the whole tensor and scatters slabs of the last axis to the workers.
r = BSR.blockstats(x, [(8, 8, 4), (16, 16, 8)]; stats = (BSR.Mean(), BSR.Var()),
                   backend = CB.DistributedBackend(CB.SerialBackend()))

want = BSR.blockstats(x, [(8, 8, 4), (16, 16, 8)]; stats = (BSR.Mean(), BSR.Var()), backend = CB.SerialBackend())
println("workers: ", Distributed.nworkers())
println("sizes:   ", BSR.scales(r))
println("matches a single process: ", all(r[i].mean ≈ want[i].mean for i in 1:length(BSR.windows(r))))

# For MPI the shape is different: each rank already holds its slab and passes it as
# `BSR.Partitioned(slab; axis = 3)` with `backend = CB.MPIBackend(CB.SerialBackend(), comm)`.
# See test/mpi_parity.jl for a worked SPMD example.
