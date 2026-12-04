# The compile store across processes (opt-in group `cache`; about a minute).
#
# `compile_store.test.jl` covers hits, misses and fallbacks inside one process. What only a fresh process
# can show is that a stored program rebuilds from disk with NOTHING traced: the call code Reactant
# generates for a thunk is registered per process, and a stored program has to bring its own. So two
# separate sessions run the same build, and the second one must hit every program and reproduce the
# first one's outputs exactly.

import StableHLOModels
using Test

@testset "compile store, across processes" begin
    root = dirname(@__DIR__)
    store = mktempdir()
    code = """
        import StableHLOModels: Lux
        import Random
        using StableHLOModels
        dev = Lux.reactant_device()
        layer = Lux.Dense(4 => 4, tanh)
        ps, st = Lux.setup(Random.Xoshiro(1), layer)
        x = (; a = dev(fill(0.5f0, 4, 3)))
        ct = (; b = dev(ones(Float32, 4, 3)))
        t = @elapsed m = CompiledHLOModule(layer, x, dev(ps), dev(st), ct; in_key = :a, out_key = :b)
        y = Array(forward(m, (; a = dev(fill(0.5f0, 4, 3))), dev(ps), dev(st))[1].b)
        g = Array(backward(m, (; a = dev(fill(0.5f0, 4, 3))), dev(ps), dev(st), (; b = dev(ones(Float32, 4, 3)))).dinputs.a)
        s = StableHLOModels.compile_store_stats()
        println("STATS=", s.hit, ",", s.miss, ",", s.skipped, ",", s.failed)
        println("BUILD=", t)
        println("CHECKSUM=", sum(y), ",", sum(g))
        """
    session() = begin
        cmd = addenv(`$(Base.julia_cmd()) --startup-file=no --project=$(joinpath(root, "test")) -e $code`,
            "STABLEHLOMODELS_COMPILE_STORE" => store, "STABLEHLOMODELS_CACHE" => "off")
        out, err = IOBuffer(), IOBuffer()
        proc = run(pipeline(ignorestatus(cmd); stdout=out, stderr=err))
        o = String(take!(out))
        success(proc) || println(String(take!(err)))
        get_(k) = (m = match(Regex("$k=(.*)"), o); m === nothing ? nothing : m.captures[1])
        return (; ok=success(proc), stats=get_("STATS"), build=get_("BUILD"), checksum=get_("CHECKSUM"))
    end
    try
        first_ = session()
        @test first_.ok && first_.stats == "0,2,0,0"                  # both programs compiled and stored
        @test length(readdir(store)) == 2
        second = session()
        @test second.ok && second.stats == "2,0,0,0"                  # both rebuilt from disk, none traced
        @test second.checksum == first_.checksum                      # and they compute the same thing
    finally
        rm(store; force=true, recursive=true)
    end
end
