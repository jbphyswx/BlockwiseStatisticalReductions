"""
    run!(ws::Workspace, plan::Plan, fields, backend) -> ws

Execute every computed node of `plan` in order into the workspace; `fields` are the raw input arrays in
binding order, or a [`Skipping`](@ref) of them. Allocation-free once the steps are compiled.
"""
function run!(ws::Workspace, p::Plan, fields::Union{Tuple,Skipping}, backend::CB.AbstractExecutionBackend)
    foreach_step(execute!, ws.steps, fields, backend)
    return ws
end
run!(ws::Workspace, p::Plan, fields::NamedTuple, backend::CB.AbstractExecutionBackend) = run!(ws, p, values(fields), backend)

execute!(s::BaseStep, fields, backend) = (boxfold!(s.out, fields, s.window, s.shape, backend); nothing)
execute!(s::CoarsenStep, fields, backend) = (boxfold!(s.out, s.parent, s.grid, s.shape, backend); nothing)
execute!(s::ComposeStep, fields, backend) = (compose!(s.out, s.a, s.b, s.axis, s.amap, s.bmap, backend); nothing)
execute!(s::ScanStep, fields, backend) = (scan!(s.out, s.parent, s.axis, s.size, s.partial, s.scratch, backend); nothing)
