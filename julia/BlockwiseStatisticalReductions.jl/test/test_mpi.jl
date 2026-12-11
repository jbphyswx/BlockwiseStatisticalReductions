using Test: Test
using MPI: MPI

# The MPI backend can only be exercised across processes.
Test.@testset "mpi" begin
    script = joinpath(@__DIR__, "mpi_parity.jl")
    Test.@test success(`$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --project=$(Base.active_project()) $script`)
end
