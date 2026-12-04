# The on-disk store of compiled programs (`enable_compile_store!`).
#
# What has to hold: a stored program is only ever reused for the program it was made from (a wrong hit
# is a silent wrong answer), and a reused one behaves exactly like a fresh compile. So: hits are
# bit-identical to misses; anything that changes the traced program (a shape, a layer hyperparameter
# held as a VALUE in a layer struct) is a miss; anything the key cannot describe (a type defined in
# `Main`) is not stored at all; and a damaged store entry falls back to compiling, with a warning.
# The cross-process half, a hit in a FRESH session, lives in `compile_store_e2e.test.jl`.

import StableHLOModels: Lux, Reactant
import Random
using Test, StableHLOModels

# Defined in Main on purpose: no package version covers its code, so it cannot be keyed.
struct MainLayer{L} <: Lux.AbstractLuxWrapperLayer{:layer}
    layer::L
end
(m::MainLayer)(x::NamedTuple, ps, st) = ((y, s) = m.layer(x.a, ps, st); ((; b=y), s))

# A script's own module is no better: it has no build id either.
module ScriptModule
struct Tag end
end

@testset "compile store" begin
    dev = Lux.reactant_device()
    rng = Random.Xoshiro(3)
    stats() = StableHLOModels.compile_store_stats()
    delta(s0) = map(-, stats(), s0)

    inputs(n) = (; a=dev(randn(rng, Float32, 4, n)))
    cts(n) = (; b=dev(randn(rng, Float32, 4, n)))
    function build(layer, n; kw...)
        ps, st = Lux.setup(Random.Xoshiro(1), layer)
        m = CompiledHLOModule(layer, inputs(n), dev(ps), dev(st), cts(n); in_key=:a, out_key=:b, kw...)
        return m, dev(ps), dev(st)
    end
    run_fwd(m, ps, st, n) = Array(forward(m, (; a=dev(fill(0.5f0, 4, n))), ps, st)[1].b)
    run_bwd(m, ps, st, n) = Array(backward(m, (; a=dev(fill(0.5f0, 4, n))), ps, st, (; b=dev(fill(1.0f0, 4, n)))).dinputs.a)

    dir = mktempdir()
    try
        # disabled: nothing is touched
        @test StableHLOModels.compile_store_dir() === nothing
        s0 = stats()
        build(Lux.Dense(4 => 4, tanh), 3)
        @test delta(s0) == (hit=0, miss=0, skipped=0, failed=0)

        @test StableHLOModels.enable_compile_store!(dir) == dir
        @test StableHLOModels.compile_store_dir() == dir

        # first build: both programs (forward, VJP) compiled and stored
        layer = Lux.Dense(4 => 4, tanh)
        s0 = stats()
        m1, ps1, st1 = build(layer, 3)
        @test delta(s0).miss == 2 && delta(s0).hit == 0 && length(readdir(dir)) == 2
        f1, b1 = run_fwd(m1, ps1, st1, 3), run_bwd(m1, ps1, st1, 3)

        # the same build again: both programs come from the store and agree exactly
        s0 = stats()
        m2, ps2, st2 = build(layer, 3)
        @test delta(s0).hit == 2 && delta(s0).miss == 0
        @test run_fwd(m2, ps2, st2, 3) == f1
        @test run_bwd(m2, ps2, st2, 3) == b1

        # anything that changes the program is a miss: a shape ...
        s0 = stats(); build(layer, 5)
        @test delta(s0).miss == 2 && delta(s0).hit == 0
        # ... and a hyperparameter held as a value, with identical types and parameter shapes
        ln1, ln2 = Lux.LayerNorm((4,); epsilon=1.0f-5), Lux.LayerNorm((4,); epsilon=1.0f-2)
        s0 = stats(); build(ln1, 3)
        @test delta(s0).miss == 2
        s0 = stats(); build(ln2, 3)
        @test delta(s0).miss == 2 && delta(s0).hit == 0
        s0 = stats(); build(ln1, 3)
        @test delta(s0).hit == 2

        # no executable bytes (a client that cannot serialize): tier 2 recompiles from the module text
        for k in readdir(dir)
            write(joinpath(dir, k, "exec.bin"), UInt8[])
        end
        s0 = stats()
        m3, ps3, st3 = build(layer, 3)
        @test delta(s0).hit == 2 && delta(s0).failed == 0
        @test run_fwd(m3, ps3, st3, 3) == f1 && run_bwd(m3, ps3, st3, 3) == b1

        # a damaged entry warns and compiles instead
        for k in readdir(dir)
            isfile(joinpath(dir, k, "meta.jls")) && write(joinpath(dir, k, "meta.jls"), "not a serialization")
        end
        s0 = stats()
        @test_logs (:warn, r"could not load a stored program") match_mode = :any build(layer, 3)
        @test delta(s0).failed >= 1
        # ... and the damaged entry is replaced, so the next build hits
        s0 = stats(); build(layer, 3)
        @test delta(s0).hit == 2 && delta(s0).failed == 0

        # types from a module inside Main are unkeyable, also as a value or a type parameter
        for x in (ScriptModule.Tag(), ScriptModule.Tag, Vector{ScriptModule.Tag}, Union{Int,ScriptModule.Tag})
            @test_throws StableHLOModels._Unkeyable StableHLOModels._describe!(IOBuffer(), x)
        end
        # type names do not depend on what is imported here
        @test StableHLOModels._qualified(Random.Xoshiro) == "Random.Xoshiro"

        # a reshaped device array cannot be hashed: compiled normally instead of failing
        s0 = stats()
        ps, st = Lux.setup(Random.Xoshiro(1), layer)
        CompiledHLOModule(layer, inputs(3), dev(ps), dev(st), (; b=reshape(dev(ones(Float32, 12)), 4, 3));
            in_key=:a, out_key=:b)
        @test delta(s0).skipped == 1 && delta(s0).hit == 1          # the VJP takes `ct`, the forward does not

        # another host CPU is another entry; the key is for the device the arguments are on
        cpu = StableHLOModels._host_cpu()
        probe() = StableHLOModels._store_key(+, (dev(ones(Float32, 2)),), Reactant.CompileOptions())
        k1, d1 = probe()
        @test d1 == Reactant.XLA.device(dev(ones(Float32, 2)))
        try
            StableHLOModels._HOST_CPU[] = "another-cpu +avx512f"
            @test first(probe()) != k1
        finally
            StableHLOModels._HOST_CPU[] = cpu
        end
        @test first(probe()) == k1

        # a type defined in Main cannot be keyed: compiled normally, nothing stored
        n0 = length(readdir(dir))
        s0 = stats()
        mm, psm, stm = build(MainLayer(Lux.Dense(4 => 4, tanh)), 3)
        @test delta(s0).skipped == 2 && delta(s0).miss == 0 && length(readdir(dir)) == n0
        @test size(run_fwd(mm, psm, stm, 3)) == (4, 3)

        # clear_compile_store! empties it; disabling stops use
        StableHLOModels.clear_compile_store!()
        @test isempty(readdir(dir))
        StableHLOModels.disable_compile_store!()
        @test StableHLOModels.compile_store_dir() === nothing
    finally
        StableHLOModels.disable_compile_store!()
        rm(dir; force=true, recursive=true)
    end
end
