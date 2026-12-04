# The compiled machinery itself: `CompiledHLOModule`, `CompiledHLOStack`, `CompiledHLOModel`.
#
# Every stage compares against the thing it is meant to REPLACE — a plain `@compile` of the same
# block, or a single-pass VJP through a module of the full depth — because "it ran and produced
# numbers" is not evidence that a chunked replay computes the same gradient as the stack it stands
# in for.
#
# The vehicle is a synthetic block defined here rather than a real architecture's. That is the
# point: this package depends on no model, so its own tests must not either. Per-architecture
# checks live with the architectures.
#
# The oracle for the STACKED stages is plain host Enzyme — no Reactant. That is deliberate on two
# counts. It is genuinely independent: one Reactant compile checking another shares any bug they
# both have. And a Reactant-compiled single-pass VJP over this fixture does not compile at all —
# `post_op_transpose_reshape` recurses until it overflows the stack, at depth 2 as readily as at
# depth 4 (it is the `Lux.Dense` on the 4-D `z` that triggers it). That is a compiler limit reached
# by the reference, not by anything under test, and a host oracle sidesteps it entirely.
#
# What each stage pins:
#   A. unstacked forward   == a plain `@compile` of the same block
#   B. unstacked backward  == a plain `@compile` of `Enzyme.gradient` over the same block
#   C. stacked forward     == one compile of the full-depth module
#   D. stacked backward    == a single-pass VJP through the full-depth module
#   E. checkpoint k        == checkpoint 1          (recompute must not change the gradient)
#   F. diff_params = false == the same input gradient, and no `dps` at all
#   G. active = (:s,)      == the same `ds`         (Const removes a cotangent, not a contribution)
#   H. active rejects a Bool input
#   I. chunk_size M > 1    == chunk_size 1          (an M-block chunk replayed K times == depth)
#   J. CompiledHLOModel    == the same two stacks driven by hand
#   L. (a layer-stack type with its own `CompiledHLOStack` method is tested by the package defining it)
#   M. stacked forward     frees chunk k-1's outputs once replaced; never the caller's inputs
#   N. stacked backward    frees what it is done with; never the caller's inputs or ct, and a repeat walk agrees
#   K. shared_ps = true    == a weight-TIED stack vs an untied one given identical parameters;
#                             `dps` must be the SUM over replays

import StableHLOModels: Lux, Reactant
import Random
using Test, StableHLOModels, Enzyme

const _T = Float32
const _C = 8          # one channel count for both `s` and `z`, so the coupling below type-checks

"""
    TestBlock(c)

A block with the shape a stacked architecture is expected to have: NamedTuple I/O, an `(s, z)`
carry that is shape-stable across blocks, and two Bool masks it actually consumes.

`s` and `z` are genuinely COUPLED in both directions — `s` is broadcast into `z` as an outer sum,
and `z` is contracted back into `s`. Without that, a stage checking `ds` would pass on a block
where the `z` path was dropped entirely, which is exactly the class of bug these stages exist to
catch.
"""
struct TestBlock{DS,DZ} <: Lux.AbstractLuxContainerLayer{(:dense_s, :dense_z)}
    dense_s::DS
    dense_z::DZ
end

TestBlock(c::Int) = TestBlock(Lux.Dense(c => c, tanh), Lux.Dense(c => c, tanh))

function (b::TestBlock)(inputs::NamedTuple, ps, st)
    s, z = inputs.s, inputs.z
    N, B = size(s, 2), size(s, 3)

    # BOTH denses run on the 3-D `s`; `z` is touched only by a broadcast in and a reduction out.
    # That is not stylistic. A `Lux.Dense` applied to the 4-D `z` reshapes internally, and those
    # reshapes send Reactant's `post_op_transpose_reshape` pass into unbounded recursion as soon as
    # more than one block lands in a single traced program — which is every multi-block chunk, and
    # any single-pass VJP over the stack. A compiler limit reached by the FIXTURE, not by anything
    # under test, but it decides what this block may be made of.
    a, st_s = b.dense_s(s, ps.dense_s, st.dense_s)                  # [C, N, B]
    c, st_z = b.dense_z(s, ps.dense_z, st.dense_z)                  # [C, N, B]

    z2 = z .+ reshape(a, _C, N, 1, B)                               # s -> z
    s2 = s .+ c .+ reshape(sum(z2; dims=3), _C, N, B) ./ N          # z -> s

    # Bool masks via `ifelse`: a traced mask's element type is not `Bool`. NOTE the zero is bound
    # OUTSIDE the `@.`: inside it, `zero(eltype(s2))` is itself broadcast into
    # `zero.(eltype.(s2))`, which limps along natively but fails under tracing with a `similar`
    # MethodError on a `Broadcasted{…,typeof(eltype)}`.
    zero_T = zero(eltype(s2))
    mr = reshape(inputs.mask, 1, N, B)
    pr = reshape(inputs.pair_mask, 1, N, N, B)
    s2 = @. ifelse(mr, s2, zero_T)
    z2 = @. ifelse(pr, z2, zero_T)

    # The masks are threaded back out unchanged, as a real block does: a
    # `Lux.Chain` feeds one block's output straight to the next, so anything dropped here is
    # missing from block 2 onward. Only the STACK narrows the result to `(; s, z)`.
    return merge(inputs, (; s=s2, z=z2)), merge(st, (; dense_s=st_s, dense_z=st_z))
end

"""
    TestStack(c, n)

`n` `TestBlock`s under `blocks`, the layout [`CompiledHLOStack`](@ref) slices.
"""
struct TestStack{B} <: Lux.AbstractLuxContainerLayer{(:blocks,)}
    blocks::B
end

TestStack(c::Int, n::Int) = TestStack(Lux.Chain(
    NamedTuple{Tuple(Symbol("block_$i") for i in 1:n)}(ntuple(_ -> TestBlock(c), n))))

function (l::TestStack)(inputs::NamedTuple, ps, st)
    out, st_b = l.blocks(inputs, ps.blocks, st.blocks)
    return (; out.s, out.z), merge(st, (; blocks=st_b))
end

_rel(a, b) = maximum(abs.(Array(a) .- Array(b))) / max(maximum(abs.(Array(b))), 1.0f-8)

# The hand-written pattern these compiled modules stand in for. Run on HOST arrays for the
# stacked stages (see the header) and, for the unstacked ones, additionally through a plain
# `@compile` so those also pin "the module adds nothing over a hand-written compile".
_ref_fwd(layer, s, z, mask, pair_mask, ps, st) = first(layer((; s, z, mask, pair_mask), ps, st))
function _ref_loss(layer, s, z, mask, pair_mask, ps, st, vs, vz)
    o = _ref_fwd(layer, s, z, mask, pair_mask, ps, st)
    return sum(o.s .* vs) + sum(o.z .* vz)
end
_ref_grad(layer, s, z, mask, pair_mask, ps, st, vs, vz) = Enzyme.gradient(
    Enzyme.Reverse, _ref_loss, Enzyme.Const(layer), s, z, Enzyme.Const(mask),
    Enzyme.Const(pair_mask), ps, Enzyme.Const(st), Enzyme.Const(vs), Enzyme.Const(vz))

# Float32 chained through `depth` blocks lands around 1e-6; 1e-4 does not flap and is still tight
# enough that a real error cannot hide behind it.
const _TOL = 1.0f-4

# A stand-in for a Lux model that a package would give a `compile` method: it only holds the builder.
struct ToyModel{F}
    build::F
end
function StableHLOModels.compile(t::ToyModel, inputs, ps, st; dev=Lux.reactant_device(), kw...)
    m = t.build(; kw...)
    ps_d, st_d = prepare_params(m, ps, st; dev)
    return m, ps_d, st_d
end

@testset "compiled machinery" begin
    N, depth, B = 6, 4, 1
    dev = Lux.reactant_device()
    rng = Random.Xoshiro(42)

    s = randn(rng, _T, _C, N, B)
    z = randn(rng, _T, _C, N, N, B)
    mask = fill(true, N, B)
    pair_mask = Array{Bool}(reshape(mask, N, 1, B) .& reshape(mask, 1, N, B))

    s_d, z_d, m_d, pm_d = dev(s), dev(z), dev(mask), dev(pair_mask)
    inputs = (; s=s_d, z=z_d, mask=m_d, pair_mask=pm_d)
    ct = (; s=dev(randn(rng, _T, _C, N, B)), z=dev(randn(rng, _T, _C, N, N, B)))

    blk = TestBlock(_C)
    ps1, st1 = Lux.setup(rng, blk)
    p1_d, s1_d = dev(ps1), dev(st1)

    m1 = CompiledHLOModule(blk, inputs, p1_d, s1_d, ct)
    ref_f = Reactant.@compile _ref_fwd(blk, s_d, z_d, m_d, pm_d, p1_d, s1_d)
    ref_g = Reactant.@compile _ref_grad(blk, s_d, z_d, m_d, pm_d, p1_d, s1_d, ct.s, ct.z)

    @testset "A. unstacked forward == a plain compile" begin
        out, _ = forward(m1, inputs, p1_d, s1_d)
        r = ref_f(blk, s_d, z_d, m_d, pm_d, p1_d, s1_d)
        @test _rel(out.s, r.s) < _TOL
        @test _rel(out.z, r.z) < _TOL
    end

    @testset "B. unstacked backward == a plain compiled VJP" begin
        g = backward(m1, inputs, p1_d, s1_d, ct)
        r = ref_g(blk, s_d, z_d, m_d, pm_d, p1_d, s1_d, ct.s, ct.z)
        @test _rel(g.dinputs.s, r[2]) < _TOL
        @test _rel(g.dinputs.z, r[3]) < _TOL
        @test _rel(g.dps.dense_s.weight, r[6].dense_s.weight) < _TOL
    end

    full = TestStack(_C, depth)
    psf, stf = Lux.setup(rng, full)
    pf_d, stf_d = dev(psf), dev(stf)
    chunk1 = TestStack(_C, 1)                       # the M = 1 chunk container

    ms = CompiledHLOStack(chunk1, inputs, pf_d, stf_d, ct; depth)
    # Host oracle — plain Enzyme over the full-depth stack, no Reactant anywhere.
    vs, vz = Array(ct.s), Array(ct.z)
    r_out = _ref_fwd(full, s, z, mask, pair_mask, psf, stf)
    r_grad = _ref_grad(full, s, z, mask, pair_mask, psf, stf, vs, vz)

    _dps_rel(dps) = maximum(1:depth) do i
        k = Symbol("block_", i)
        _rel(getproperty(dps.blocks, k).dense_s.weight,
             getproperty(r_grad[6].blocks, k).dense_s.weight)
    end

    @testset "C. stacked forward == one compile of the full depth" begin
        out, _ = forward(ms, inputs, pf_d, stf_d)
        @test _rel(out.s, r_out.s) < _TOL
        @test _rel(out.z, r_out.z) < _TOL
    end

    @testset "M. forward frees replaced chunk outputs, never the caller's" begin
        # `forward` finalizes chunk k-1's outputs as soon as chunk k has replaced them. A manual
        # free is only safe if it never reaches a buffer someone else still holds: the caller's
        # inputs (chunk 1's), or a result that is fed straight back in, as a recycling loop does.
        # A freed buffer read afterwards is a use-after-free, so every check here READS.
        before = (; s=Array(inputs.s), z=Array(inputs.z))
        f0 = StableHLOModels.FORWARD_FREED_BYTES[]
        out, _ = forward(ms, inputs, pf_d, stf_d)
        freed = StableHLOModels.FORWARD_FREED_BYTES[] - f0
        # chunks 2…depth each free the `s` and `z` chunk k-1 produced — the last chunk's are the result
        @test freed == (depth - 1) * sizeof(_T) * (length(s) + length(z))
        @test Array(inputs.s) == before.s
        @test Array(inputs.z) == before.z
        @test _rel(out.s, r_out.s) < _TOL
        @test _rel(out.z, r_out.z) < _TOL

        # The result as the next call's input: that call's chunk 1 inputs are the caller's again.
        res = (; s=Array(out.s), z=Array(out.z))
        out2, _ = forward(ms, merge(inputs, (; out.s, out.z)), pf_d, stf_d)
        @test Array(out.s) == res.s
        @test Array(out.z) == res.z
        r2 = _ref_fwd(full, res.s, res.z, mask, pair_mask, psf, stf)
        @test _rel(out2.s, r2.s) < _TOL
        @test _rel(out2.z, r2.z) < _TOL
    end

    g_ck1 = backward(ms, inputs, pf_d, stf_d, ct)
    @testset "D. stacked backward == a single-pass VJP" begin
        @test _rel(g_ck1.dinputs.s, r_grad[2]) < _TOL
        @test _rel(g_ck1.dinputs.z, r_grad[3]) < _TOL
        @test _dps_rel(g_ck1.dps) < _TOL
    end

    @testset "N. backward frees dead buffers, never the caller's" begin
        # The reverse walk finalizes chunk outputs, recomputed inputs, consumed cotangents and spent
        # checkpoints as it goes. D pins the gradient against the host oracle; this pins the safety
        # side: the caller's `inputs` and `ct` survive, and a second walk over the SAME arguments
        # reproduces the gradient — a buffer freed while still needed (a checkpoint, a cotangent)
        # reads as garbage and would break it. Checkpoint 2 exercises checkpoints that must outlive
        # the forward pass and die after their own segment.
        before = (; s=Array(inputs.s), z=Array(inputs.z), cs=Array(ct.s), cz=Array(ct.z))
        for k in (1, 2)
            mk = k == 1 ? ms : CompiledHLOStack(chunk1, inputs, pf_d, stf_d, ct; depth, checkpoint=k)
            b0 = StableHLOModels.BACKWARD_FREED_BYTES[]
            g1 = backward(mk, inputs, pf_d, stf_d, ct)
            @test StableHLOModels.BACKWARD_FREED_BYTES[] > b0
            d1 = (; s=Array(g1.dinputs.s), z=Array(g1.dinputs.z))
            g2 = backward(mk, inputs, pf_d, stf_d, ct)
            @test Array(g2.dinputs.s) == d1.s
            @test Array(g2.dinputs.z) == d1.z
            @test Array(inputs.s) == before.s
            @test Array(inputs.z) == before.z
            @test Array(ct.s) == before.cs
            @test Array(ct.z) == before.cz
            @test _rel(g1.dinputs.s, r_grad[2]) < _TOL
        end
    end

    @testset "E. recompute does not change the gradient" begin
        for k in (2, depth)
            mk = CompiledHLOStack(chunk1, inputs, pf_d, stf_d, ct; depth, checkpoint=k)
            g = backward(mk, inputs, pf_d, stf_d, ct)
            @test _rel(g.dinputs.s, g_ck1.dinputs.s) < _TOL
            @test _rel(g.dinputs.z, g_ck1.dinputs.z) < _TOL
        end
    end

    @testset "F. diff_params=false keeps ds and drops dps" begin
        mf = CompiledHLOStack(chunk1, inputs, pf_d, stf_d, ct; depth, diff_params=false)
        g = backward(mf, inputs, pf_d, stf_d, ct)
        @test g.dps === nothing
        @test _rel(g.dinputs.s, g_ck1.dinputs.s) < _TOL
        @test _rel(g.dinputs.z, g_ck1.dinputs.z) < _TOL
    end

    @testset "G. an inactive input keeps its forward contribution" begin
        # Marking `z` Const removes its COTANGENT, not its contribution to the forward — so `ds`
        # must be unchanged. Unstacked, because a stacked module rejects a Const carry.
        ma = CompiledHLOModule(blk, inputs, p1_d, s1_d, ct; active=(:s,))
        g = backward(ma, inputs, p1_d, s1_d, ct)
        @test !haskey(g.dinputs, :z)
        r = ref_g(blk, s_d, z_d, m_d, pm_d, p1_d, s1_d, ct.s, ct.z)
        @test _rel(g.dinputs.s, r[2]) < _TOL
    end

    @testset "H. active rejects a Bool input" begin
        @test_throws ArgumentError CompiledHLOModule(blk, inputs, p1_d, s1_d, ct;
                                                     active=(:s, :mask))
    end

    @testset "I. an M-block chunk replayed == depth single blocks" begin
        for M in (2, depth)
            depth % M == 0 || continue
            mc = CompiledHLOStack(TestStack(_C, M), inputs, pf_d, stf_d, ct; depth, chunk_size=M)
            out, _ = forward(mc, inputs, pf_d, stf_d)
            g = backward(mc, inputs, pf_d, stf_d, ct)
            @test _rel(out.s, r_out.s) < _TOL
            @test _rel(out.z, r_out.z) < _TOL
            @test _rel(g.dinputs.s, g_ck1.dinputs.s) < _TOL
            @test _rel(g.dinputs.z, g_ck1.dinputs.z) < _TOL
            @test _dps_rel(g.dps) < _TOL
        end
    end

    @testset "J. CompiledHLOModel == the same stacks driven by hand" begin
        half = depth ÷ 2
        f1, f2 = TestStack(_C, half), TestStack(_C, half)
        p1, t1 = dev.(Lux.setup(rng, f1))
        p2, t2 = dev.(Lux.setup(rng, f2))

        e1 = CompiledHLOStack(chunk1, inputs, p1, t1, ct; depth=half)
        e2 = CompiledHLOStack(chunk1, inputs, p2, t2, ct; depth=half)
        model = CompiledHLOModel(:a => e1, :b => e2; inputs)
        ps_m, st_m = (; a=p1, b=p2), (; a=t1, b=t2)

        o1, _ = forward(e1, inputs, p1, t1)
        mid = merge(inputs, o1)
        o2, _ = forward(e2, mid, p2, t2)
        gb = backward(e2, mid, p2, t2, ct)
        ga = backward(e1, inputs, p1, t1,
                      NamedTuple{keys(ct)}(map(k -> getproperty(gb.dinputs, k), keys(ct))))

        out, _ = model(inputs, ps_m, st_m)
        g = backward(model, inputs, ps_m, st_m, ct)
        @test _rel(out.s, o2.s) < _TOL
        @test _rel(out.z, o2.z) < _TOL
        @test _rel(g.dinputs.s, ga.dinputs.s) < _TOL
        @test _rel(g.dinputs.z, ga.dinputs.z) < _TOL
        @test _rel(g.dps.b.blocks.block_1.dense_s.weight,
                   gb.dps.blocks.block_1.dense_s.weight) < _TOL
    end

    @testset "O. compiled types carry no per-compile tag, and still infer" begin
        # A Reactant `Thunk`'s type holds a tag unique to its compile. Held with that type, it made every
        # type above it new in every session, out of reach of the JIT cache (see `CompiledProgram`).
        tagged(T) = occursin("_reactant#", string(T))
        rtype(::StableHLOModels.CompiledProgram{R}) where {R} = R
        for m in (m1, ms, CompiledHLOModel(:a => ms; inputs))
            @test !tagged(typeof(m))
        end
        for t in (m1.fwd, m1.vjp, ms.fwd, ms.vjp)
            @test isconcretetype(rtype(t))
        end
        # The thunk is called dynamically, but its asserted return type keeps the callers inferred.
        @test_nowarn @inferred forward(m1, inputs, p1_d, s1_d)
        @test_nowarn @inferred backward(m1, inputs, p1_d, s1_d, ct)
        # A stack's call site. Only its outputs come from the thunk: the chunk's state is sliced with keys built at
        # run time (`ps_key(i)`), and `forward`'s loop starts its accumulator as `nothing`, so neither infers fully.
        rt = Base.infer_return_type(StableHLOModels._chunk_step, map(typeof, (ms, inputs, pf_d, stf_d, stf_d, 1)))
        @test isconcretetype(fieldtype(rt, 1))
    end

    @testset "call and compile" begin
        half = depth ÷ 2
        f1, f2 = TestStack(_C, half), TestStack(_C, half)
        p1, t1 = Lux.setup(rng, f1)
        p2, t2 = Lux.setup(rng, f2)
        p1d, t1d, p2d, t2d = dev(p1), dev(t1), dev(p2), dev(t2)
        build(; kw...) = CompiledHLOModel(
            :a => CompiledHLOStack(chunk1, inputs, p1d, t1d, ct; depth=half),
            :b => CompiledHLOStack(chunk1, inputs, p2d, t2d, ct; depth=half); inputs)

        # `compile` is a generic function a package adds a method to; the parameters come back on the device
        @test_throws MethodError compile(f1, inputs, p1, t1)
        m, ps_d, st_d = compile(ToyModel(build), inputs, (; a=p1, b=p2), (; a=t1, b=t2); dev)
        @test m isa CompiledHLOModel
        @test !(ps_d.a.blocks.block_1.dense_s.weight isa Array)

        # the call of a compiled model walks its entries (the Lux interface at the bottom of the layering); `forward`
        # runs one compiled program and is not defined for a model
        fresh() = (; s=dev(s), z=dev(z), mask=dev(mask), pair_mask=dev(pair_mask))   # a call may donate its inputs
        o_call, _ = m(fresh(), ps_d, st_d)
        e1, e2 = StableHLOModels.entries(m)
        o1, _ = forward(e1, fresh(), ps_d.a, st_d.a)
        o2, _ = forward(e2, merge(fresh(), o1), ps_d.b, st_d.b)
        @test _rel(o_call.s, o2.s) == 0
        @test _rel(o_call.z, o2.z) == 0
        @test_throws MethodError forward(m, fresh(), ps_d, st_d)
    end

    @testset "constructor does not consume its arguments" begin
        # XLA may DONATE an input buffer — write an output into it, leaving its contents undefined.
        # The constructor runs a real forward to discover output shapes, so without a defensive
        # copy that probe spends the caller's buffers and the caller's very next `forward` reads
        # dead memory. It fails SILENTLY: a donated buffer holds plausible garbage.
        #
        # This is what made AlphaFold2's structure module look like a compilation error for a
        # while. It was not: with fresh inputs the compiled module matches native to 7.3e-07.
        probe_in = (; s=dev(copy(s)), z=dev(copy(z)), mask=dev(copy(mask)),
                    pair_mask=dev(copy(pair_mask)))
        before = (s=copy(Array(probe_in.s)), z=copy(Array(probe_in.z)))

        m = CompiledHLOModule(blk, probe_in, p1_d, s1_d, ct; compile_backward=false)
        @test Array(probe_in.s) == before.s     # untouched by construction
        @test Array(probe_in.z) == before.z

        # …and the outputs the caller then gets must be the real ones, not a probe's leftovers.
        o1, _ = forward(m, probe_in, p1_d, s1_d)
        r = ref_f(blk, s_d, z_d, m_d, pm_d, p1_d, s1_d)
        @test _rel(o1.s, r.s) < _TOL
        @test _rel(o1.z, r.z) < _TOL
    end

    @testset "K. shared_ps sums dps over replays" begin
        # Reference: an UNTIED stack of the same depth with every block bound to the same values.
        # Its forward equals the tied stack's, and its per-block gradients must SUM to the tied
        # stack's single `dps` — the property that breaks silently if the sum is dropped, since the
        # shapes are identical either way.
        tied = CompiledHLOStack(blk, inputs, p1_d, s1_d, ct; depth, shared_ps=true)
        out, _ = forward(tied, inputs, p1_d, s1_d)
        g = backward(tied, inputs, p1_d, s1_d, ct)

        rep = TestStack(_C, depth)
        bind(nt) = NamedTuple{Tuple(Symbol("block_", i) for i in 1:depth)}(
            ntuple(_ -> deepcopy(nt), depth))
        pr_h, sr_h = (; blocks=bind(ps1)), (; blocks=bind(st1))
        ro = _ref_fwd(rep, s, z, mask, pair_mask, pr_h, sr_h)
        rgr = _ref_grad(rep, s, z, mask, pair_mask, pr_h, sr_h, vs, vz)

        want = sum(Array(getproperty(rgr[6].blocks, Symbol("block_", i)).dense_s.weight)
                   for i in 1:depth)
        @test _rel(out.s, ro.s) < _TOL
        @test _rel(out.z, ro.z) < _TOL
        @test _rel(g.dinputs.s, rgr[2]) < _TOL
        @test _rel(g.dinputs.z, rgr[3]) < _TOL
        @test _rel(g.dps.dense_s.weight, want) < _TOL
    end
end
