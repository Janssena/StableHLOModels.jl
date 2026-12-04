# `loss_cotangent`: the host-side seed of a loss.
#
# What has to hold: the cotangent over the seedable keys is the loss's gradient, and a loss that depends on any
# other float of `outputs`, however it is nested, is refused by name. A term that went missing silently would
# leave a gradient that looks reasonable and is wrong. No model is compiled here.

import StableHLOModels: Reactant
using Test, StableHLOModels

@testset "loss_cotangent" begin
    dev(x) = Reactant.to_rarray(x)
    outputs = (; pos=dev(Float32[1, 2]), z=Float32[2 3], sm=(; frames=Float32[3, 4], idx=[1, 2]),
        ptm=0.5f0, iptm=Reactant.ConcreteRNumber(0.25f0), plddt=Float32[7], mask=[true, false],
        num=3, conf=nothing, tag=:a, traj=[Float32[1], Float32[2]], tup=(Float32[5], 1))
    seedable = (:pos, :z, :absent)
    target = Float32[0, 1]

    # seedable arrays, mixed with constants: a captured target, a Bool mask, an integer
    value, ct = loss_cotangent(o -> sum(abs2, (o.pos .- target) .* o.mask) + sum(o.z) * o.num, outputs, seedable)
    @test value == 16 && keys(ct) == (:pos, :z)
    @test ct.pos == Float32[2, 0] && ct.z == Float32[3 3]
    # every seedable key present comes back, as zeros where the loss does not read it
    @test loss_cotangent(o -> sum(o.pos), outputs, seedable)[2].z == zeros(Float32, 1, 2)

    # a seedable scalar is seeded like an array
    @test loss_cotangent(o -> 10 * o.ptm, outputs, (:ptm,))[2] == (; ptm=10.0f0)

    # anything else the loss depends on is refused, by its path
    for (loss, path) in (
            (o -> sum(o.pos) + sum(o.sm.frames), "sm.frames"),      # a missing term beside a good one
            (o -> sum(o.sm.frames .* o.sm.idx), "sm.frames"),
            (o -> 10 * o.ptm, "ptm"),
            (o -> o.iptm * sum(o.pos), "iptm"),
            (o -> sum(o.plddt), "plddt"),
            (o -> sum(o.traj[2]), "traj.2"),
            (o -> sum(o.tup[1]), "tup.1"))
        @test_throws "cannot seed: $path (" loss_cotangent(loss, outputs, seedable)
    end
end
