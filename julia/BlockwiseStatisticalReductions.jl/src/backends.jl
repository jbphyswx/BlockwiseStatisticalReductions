using ComputationalBackends: ComputationalBackends as CB

extension_trigger(::CB.AbstractThreadedBackend) = "OhMyThreads"
extension_trigger(::CB.AbstractGPUBackend) = "KernelAbstractions"
extension_trigger(::CB.AbstractMPIBackend) = "MPI"
extension_trigger(::CB.AbstractDistributedBackend) = "Distributed"

missing_extension(b::CB.AbstractExecutionBackend) =
    throw(ArgumentError("backend $(typeof(b)) requires `using $(extension_trigger(b))` to load its BlockwiseStatisticalReductions extension"))
missing_extension(b::CB.AbstractAutoBackend) =
    throw(ArgumentError("$(typeof(b)) must be resolved to a concrete backend before kernels run"))

"""
    kernel_limits(backend, N) -> KernelLimits

Planner limits for a backend on `N`-dimensional data (defined after the planner types are loaded).
"""
function kernel_limits end

"`true` when this package's kernels for `backend` are loaded; each backend's extension adds its method."
has_kernels(::CB.AbstractExecutionBackend) = false
has_kernels(::CB.AbstractSerialBackend) = true

"""
    device_backend(x) -> Union{Nothing,CB.AbstractGPUBackend}

The device backend array `x` lives on, or `nothing` for host memory. The KernelAbstractions extension
adds the method for arrays.
"""
device_backend(x) = nothing

"""
    resolve_backend(backend, fields::Tuple) -> backend

Concretize a backend for `fields`. Everything but `AutoBackend` resolves to itself; `AutoBackend`
picks the device backend of the fields when they are device arrays, else threads when their kernels
are loaded and more than one thread is available, else serial. Fields on different devices throw.
ComputationalBackends deliberately leaves this to the consumer.
"""
resolve_backend(b::CB.AbstractExecutionBackend, fields::Tuple) = b
function resolve_backend(::CB.AbstractAutoBackend, fields::Tuple)
    dev = device_backend(first(fields))
    all(f -> device_backend(f) == dev, fields) ||
        throw(ArgumentError("input fields live on different devices; move them to one or pass `backend`"))
    dev === nothing || return dev
    has_kernels(CB.ThreadedBackend()) && Threads.nthreads() > 1 && return CB.ThreadedBackend()
    return CB.SerialBackend()
end
