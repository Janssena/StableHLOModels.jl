# `in_key` / `out_key`: array I/O at the compiled boundary.
#
# The property that matters is EQUIVALENCE to the hand-written adapter these keywords exist to make
# unnecessary — not merely that they run. So each case is checked against a `Keyed` wrapper doing
# the same mapping by hand, forward and reverse, and required to agree EXACTLY: the mapping is
# field access on a NamedTuple whose keys are known at trace time, so it must not perturb a single
# bit of the compiled program.

import StableHLOModels: Lux, Reactant
import Random
using Test, StableHLOModels, Enzyme

# The wrapper being replaced: array-in / array-out adapted to NamedTuple I/O.
struct Keyed{IN,OUT,L} <: Lux.AbstractLuxWrapperLayer{:layer}
    layer::L
end
Keyed(l, i::Symbol, o::Symbol) = Keyed{i,o,typeof(l)}(l)
(k::Keyed{IN,OUT})(x::NamedTuple, ps, st) where {IN,OUT} =
    ((y, s) = k.layer(getproperty(x, IN), ps, st); (NamedTuple{(OUT,)}((y,)), s))

# Only the OUTPUT is bare: a layer that already takes a NamedTuple but returns one array, which is
# the common shape among the model packages' stacks and embedders.
struct BareOut{L} <: Lux.AbstractLuxWrapperLayer{:layer}
    layer::L
end
(b::BareOut)(x::NamedTuple, ps, st) = b.layer(x.a, ps, st)

@testset "keyed array I/O" begin
    T = Float32
    dev = Lux.reactant_device()
    rng = Random.Xoshiro(42)

    bare = Lux.Dense(4 => 4)
    ps, st = Lux.setup(rng, bare)
    inputs = (; a=dev(randn(rng, T, 4, 2, 2)))
    ct = (; b=dev(randn(rng, T, 4, 2, 2)))

    @testset "in_key + out_key == a hand-written adapter" begin
        mW = CompiledHLOModule(Keyed(bare, :a, :b), inputs, dev(ps), dev(st), ct)
        mK = CompiledHLOModule(bare, inputs, dev(ps), dev(st), ct; in_key=:a, out_key=:b)

        @test output_keys(mK) == output_keys(mW) == (:b,)

        oW, _ = forward(mW, inputs, dev(ps), dev(st))
        oK, _ = forward(mK, inputs, dev(ps), dev(st))
        @test Array(oK.b) == Array(oW.b)

        gW = backward(mW, inputs, dev(ps), dev(st), ct)
        gK = backward(mK, inputs, dev(ps), dev(st), ct)
        @test Array(gK.dinputs.a) == Array(gW.dinputs.a)
        @test Array(gK.dps.weight) == Array(gW.dps.weight)
        @test Array(gK.dps.bias) == Array(gW.dps.bias)
    end

    @testset "out_key alone, for a NamedTuple-in / array-out layer" begin
        mK = CompiledHLOModule(BareOut(bare), inputs, dev(ps), dev(st), ct; out_key=:b)
        @test output_keys(mK) == (:b,)
        o, _ = forward(mK, inputs, dev(ps), dev(st))
        ref, _ = bare(Array(inputs.a), ps, st)
        @test Array(o.b) ≈ ref
    end

    @testset "plain arrays in and out" begin
        # The point of the façade: a STOCK Lux layer, with no NamedTuple anywhere in sight.
        x, v = dev(randn(rng, T, 4, 2, 2)), dev(randn(rng, T, 4, 2, 2))
        m = CompiledHLOModule(bare, x, dev(ps), dev(st), v)

        o, _ = forward(m, x, dev(ps), dev(st))
        @test o isa AbstractArray            # an array in, an array out — not a NamedTuple
        ref, _ = bare(Array(x), ps, st)
        @test Array(o) ≈ ref

        g = backward(m, x, dev(ps), dev(st), v)
        @test g.dinputs isa AbstractArray     # `dinputs` mirrors `inputs`

        # …and it must agree exactly with the equivalent keyed build, since array mode is only a
        # façade over that same compiled path.
        mk_ = CompiledHLOModule(bare, (; a=x), dev(ps), dev(st), (; b=v); in_key=:a, out_key=:b)
        ok_, _ = forward(mk_, (; a=x), dev(ps), dev(st))
        gk_ = backward(mk_, (; a=x), dev(ps), dev(st), (; b=v))
        @test Array(o) == Array(ok_.b)
        @test Array(g.dinputs) == Array(gk_.dinputs.a)
        @test Array(g.dps.weight) == Array(gk_.dps.weight)
    end

    @testset "array mode is refused as a CompiledHLOModel entry" begin
        # Names are genuinely required there: the model merges outputs into a shared carry.
        m = CompiledHLOModule(bare, dev(randn(rng, T, 4, 2, 2)), dev(ps), dev(st),
                              dev(randn(rng, T, 4, 2, 2)))
        @test_throws ArgumentError CompiledHLOModel(:only_entry => m)
    end

    @testset "an unadapted layer is left unwrapped" begin
        # Diagnostics must keep naming the model's layer, not an adapter — the reason `_adapt`
        # returns the layer itself when neither key is given.
        m = CompiledHLOModule(bare, inputs, dev(ps), dev(st), ct; in_key=:a, out_key=:b)
        @test occursin("Dense", sprint(show, m))
    end
end
