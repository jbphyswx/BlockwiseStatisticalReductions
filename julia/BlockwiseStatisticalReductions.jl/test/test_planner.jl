using Test: Test
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using ComputationalBackends: ComputationalBackends as CB

requested_hows(p) = [p.how[k] for k in p.outputs]

Test.@testset "planner" begin
    Test.@testset "divisor chain telescopes into one base pass" begin
        shape = (256, 256)
        p = BSR.plan(shape, BSR.resolve([2, 4, 8, 16, 32], shape))
        BSR.check(p)
        Test.@test length(BSR.base_nodes(p)) == 1
        Test.@test BSR.sizes(p.nodes[BSR.base_nodes(p)[1]]) == (2, 2)
        Test.@test all(h -> h isa BSR.Coarsen, [p.how[k] for k in p.outputs[2:end]])
        Test.@test BSR.input_passes(p) ≈ 1
        # each level merges every cell of the level below once: N(1 + 1/4 + 1/16 + …) < 4N/3
        Test.@test BSR.total_cost(p, 8, 24).merges < 4 / 3 * prod(shape)
    end

    Test.@testset "gcd sharing adds a finer intermediate" begin
        shape = (360, 360)
        p = BSR.plan(shape, BSR.resolve([4, 6, 12], shape))
        BSR.check(p)
        Test.@test length(BSR.base_nodes(p)) == 1
        Test.@test BSR.sizes(p.nodes[BSR.base_nodes(p)[1]]) == (2, 2)
        Test.@test !p.nodes[BSR.base_nodes(p)[1]].requested
        Test.@test all(h -> h isa BSR.Coarsen, requested_hows(p))
        Test.@test BSR.input_passes(p) ≈ 1
        # the cheapest parent of 12 is 6 (or 4), never 2
        k12 = p.outputs[3]
        Test.@test BSR.sizes(p.nodes[p.how[k12].parent]) in ((6, 6), (4, 4))
    end

    Test.@testset "anisotropic and partial targets" begin
        shape = (100, 64, 10)
        p = BSR.plan(shape, BSR.resolve([(2, 2, 1), (4, 4, 1), (8, 4, 1), (8, 8, 2)], shape; edge = BSR.Partial()))
        BSR.check(p)
        Test.@test length(BSR.base_nodes(p)) == 1
        # `partial` survives only where a window really is clipped (100 is not a multiple of 8)
        clipped = p.nodes[p.outputs[3]].window
        Test.@test clipped[1].partial && !BSR.uniform_length(clipped[1])
        Test.@test !p.nodes[p.outputs[1]].window[1].partial
    end

    Test.@testset "dense sizes share work instead of one pass each" begin
        for (shape, mk) in (((512,), s -> (BSR.strided(512, s, 1, BSR.Truncate()),)),
                            ((512, 512), s -> (BSR.strided(512, s, 1, BSR.Truncate()), BSR.strided(512, s, 1, BSR.Truncate()))))
            targets = [mk(s) for s in 2:9]
            p = BSR.plan(shape, targets)
            BSR.check(p)
            limits = BSR.kernel_limits(CB.SerialBackend(), length(shape))
            modelled(q) = sum(BSR.seconds(BSR.cost(q.how[k], q.nodes[k], q.nodes, 8, 24), limits) for k in q.order)
            Test.@test modelled(p) <= modelled(BSR.plan(shape, targets; chains = false))
            Test.@test length(BSR.base_nodes(p)) < length(targets)
            Test.@test any(h -> h isa Union{BSR.Scan,BSR.Compose}, requested_hows(p))
            Test.@test count(k -> BSR.sizes(p.nodes[k]) == ntuple(_ -> 1, length(shape)), eachindex(p.nodes)) <= 1
        end
    end

    Test.@testset "base boxes respect the tile limit" begin
        shape = (1024, 1024)
        limits = BSR.kernel_limits(CB.SerialBackend(), 2)
        p = BSR.plan(shape, BSR.resolve([128], shape))
        BSR.check(p)
        Test.@test p.how[p.outputs[1]] isa BSR.Coarsen
        Test.@test prod(BSR.sizes(p.nodes[BSR.base_nodes(p)[1]])) <= limits.max_tile_elements
        Test.@test BSR.input_passes(p) ≈ 1
    end

    Test.@testset "anchored and centered windows plan" begin
        shape = (100, 40)
        w = (BSR.anchored(100, 7, [0, 30, 93]), BSR.tiled(40, 5, BSR.Centered()))
        BSR.check(BSR.plan(shape, [w]))
    end

    Test.@testset "outputs never share a buffer" begin
        shape = (1024, 1024)
        p = BSR.plan(shape, BSR.resolve([4, 6, 12, 24], shape))
        BSR.check(p)
        Test.@test length(unique(p.buffer[p.outputs])) == length(p.outputs)
    end
end
