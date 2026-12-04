# Shape buckets and padding: `ShapeLadder`, `PadSpec`, `choose_bucket`, `BucketedModel`.
#
# The pure parts (ladder, bucket choice, padding of host arrays) need no compile. The `BucketedModel`
# stages compile a tiny masked layer on Reactant's CPU client and check three things a user relies on:
#
#   * an input smaller than a built bucket REUSES it (one compile serves many sizes),
#   * the unpadded result equals a plain host evaluation of the same layer at the real size,
#   * all three ways of saying how to pad (user functions, a `PadSpec`, a registered spec) agree.

import StableHLOModels: Lux, Reactant
import Random
using Test, StableHLOModels, TOML
import StableHLOModels: real_dims, pad_inputs, unpad_outputs, built_buckets, declared_buckets, warm!

@testset "ShapeLadder / choose_bucket" begin
    l = ShapeLadder(step=8, max_waste=4.0)
    @test StableHLOModels.bucket_for(l, (N=1,)) == (N=8,)
    @test StableHLOModels.bucket_for(l, (N=8,)) == (N=8,)
    @test StableHLOModels.bucket_for(l, (N=9,)) == (N=16,)
    @test StableHLOModels.bucket_for(l, (N=9, M=33)) == (N=16, M=40)
    # per-dimension steps
    l2 = ShapeLadder(step=(N=8, M=32))
    @test StableHLOModels.bucket_for(l2, (N=9, M=33)) == (N=16, M=64)
    # a geometric ladder skips rungs: 8, 16, 32, 64 rather than every multiple of 8
    g = ShapeLadder(step=8, growth=2.0)
    @test StableHLOModels.bucket_for(g, (N=17,)) == (N=32,)
    @test StableHLOModels.bucket_for(g, (N=33,)) == (N=64,)
    @test_throws ArgumentError ShapeLadder(growth=0.5)
    @test_throws ArgumentError ShapeLadder(max_waste=0.5)

    # nothing built: a new bucket at the next rung
    @test StableHLOModels.choose_bucket(l, [], [], (N=5,)) == (:new, (N=8,))
    # a built bucket that holds the input within the waste budget is reused: (8/5)^2 = 2.56 ≤ 4
    @test StableHLOModels.choose_bucket(l, [(N=8,)], [], (N=5,)) == (:reuse, (N=8,))
    # one that holds it but wastes too much ((24/5)^2 = 23) is not; the next rung is built instead
    @test StableHLOModels.choose_bucket(l, [(N=24,)], [], (N=5,)) == (:new, (N=8,))
    # ... and when that rung already exists, it is reused even beyond the budget: nothing cheaper exists
    @test StableHLOModels.choose_bucket(l, [(N=8,)], [], (N=3,)) == (:reuse, (N=8,))
    # the least wasteful of several is chosen
    @test StableHLOModels.choose_bucket(l, [(N=24,), (N=16,)], [], (N=12,)) == (:reuse, (N=16,))
    # a bucket that is too small never qualifies
    @test StableHLOModels.choose_bucket(l, [(N=8,)], [], (N=9,)) == (:new, (N=16,))
    # built beats declared; a declared bucket is built rather than inventing a size
    @test StableHLOModels.choose_bucket(l, [(N=8,)], [(N=16,)], (N=6,)) == (:reuse, (N=8,))
    @test StableHLOModels.choose_bucket(l, [], [(N=16,)], (N=10,)) == (:build, (N=16,))
    # two dimensions: both must fit, and the waste is the product of the ratios
    @test StableHLOModels.choose_bucket(l, [(N=8, M=32)], [], (N=8, M=40)) == (:new, (N=8, M=40))
end

@testset "PadSpec" begin
    spec = PadSpec(inputs=(x=(N=2,), mask=(N=1,), pair=(N=(1, 2),), aatype=(N=1,), other=(;)),
        outputs=(h=(N=2,), pairout=(N=(1, 2),)), fill=(aatype=20,))
    inputs = (x=ones(Float32, 4, 3), mask=fill(true, 3), pair=ones(Float32, 3, 3), aatype=[1, 2, 3], other=[1, 2])

    @test real_dims(spec, inputs) == (N=3,)
    p = pad_inputs(spec, inputs, (N=5,))
    @test size(p.x) == (4, 5) && p.x[:, 1:3] == ones(4, 3) && all(==(0), p.x[:, 4:5])
    @test p.mask == [true, true, true, false, false] && eltype(p.mask) == Bool
    @test size(p.pair) == (5, 5) && sum(p.pair) == 9
    @test p.aatype == [1, 2, 3, 20, 20]                    # `fill` honoured
    @test p.other === inputs.other                          # unmentioned/empty keys pass through
    @test pad_inputs(spec, inputs, (N=3,)).x === inputs.x   # an exact fit copies nothing

    @test_throws ArgumentError pad_inputs(spec, inputs, (N=2,))        # never truncates
    @test_throws ArgumentError pad_inputs(spec, inputs, (M=5,))
    # disagreeing sizes and missing keys are reported, not guessed
    @test_throws ArgumentError real_dims(spec, merge(inputs, (; mask=fill(true, 4))))
    @test_throws ArgumentError real_dims(spec, (; x=ones(Float32, 4, 3)))

    outs = (h=reshape(collect(1.0f0:20.0f0), 4, 5), pairout=ones(Float32, 5, 5), keep=[1.0, 2.0])
    u = unpad_outputs(spec, outs, (N=3,))
    @test u.h == outs.h[:, 1:3] && size(u.pairout) == (3, 3) && u.keep === outs.keep
    @test unpad_outputs(spec, outs, (N=5,)).h === outs.h
end

# ── a tiny layer whose masks keep padding inert ─────────────────────────────────────────────────

struct MaskedDense{D} <: Lux.AbstractLuxContainerLayer{(:dense,)}
    dense::D
end

function (l::MaskedDense)(inputs::NamedTuple, ps, st)
    h, sd = l.dense(inputs.x, ps.dense, st.dense)                       # [H, N]
    zero_T, one_T = zero(eltype(h)), one(eltype(h))
    m = reshape(inputs.mask, 1, size(inputs.mask, 1))
    hm = @. ifelse(m, h, zero_T)
    cnt = sum(@. ifelse(inputs.mask, one_T, zero_T))
    pooled = vec(sum(hm; dims=2)) ./ cnt
    return (; h=hm, pooled), merge(st, (; dense=sd))
end

# A layer that ignores its mask: padding is NOT invariant for it, which the check must report.
struct LeakyDense{D} <: Lux.AbstractLuxContainerLayer{(:dense,)}
    dense::D
end

function (l::LeakyDense)(inputs::NamedTuple, ps, st)
    h, sd = l.dense(inputs.x, ps.dense, st.dense)
    pooled = vec(sum(h; dims=2)) ./ size(h, 2)
    return (; h, pooled), merge(st, (; dense=sd))
end

const _H = 3
const _SPEC = PadSpec(inputs=(x=(N=2,), mask=(N=1,)), outputs=(h=(N=2,),))
StableHLOModels.pad_spec(::StableHLOModels.StaticSymbol{:masked_dense_test}) = _SPEC

@testset "BucketedModel" begin
    rng = Random.Xoshiro(7)
    dev = Lux.reactant_device()
    layer = MaskedDense(Lux.Dense(4 => _H, tanh))
    ps, st = Lux.setup(rng, layer)

    nbuilds = Ref(0)
    function build(padded, bucket)
        nbuilds[] += 1
        n = size(padded.x, 2)
        ct = (; h=dev(zeros(Float32, _H, n)), pooled=dev(zeros(Float32, _H)))
        return CompiledHLOModule(layer, dev(padded), dev(ps), dev(st), ct; active=(:x,), compile_backward=false)
    end
    make(n) = (x=randn(rng, Float32, 4, n), mask=fill(true, n))
    reference(inputs) = first(layer(inputs, ps, st))               # plain host evaluation, no padding

    spec = _SPEC
    ladder = ShapeLadder(step=8, max_waste=4.0)
    bm = BucketedModel(build, ps, st; spec, ladder)

    # one compile serves several sizes, and each result is the real-size result
    for n in (5, 7, 8)
        inputs = make(n)
        out = bm(inputs)
        ref = reference(inputs)
        @test size(out.h) == (_H, n)
        @test maximum(abs.(Array(out.h) .- ref.h)) < 1.0f-5
        @test maximum(abs.(Array(out.pooled) .- ref.pooled)) < 1.0f-5
    end
    @test built_buckets(bm) == [(N=8,)] && nbuilds[] == 1

    # an input the built bucket cannot hold compiles the next rung; a small one then reuses the first
    out = bm(make(20))
    @test sort(built_buckets(bm); by=b -> b.N) == [(N=8,), (N=24,)] && nbuilds[] == 2
    bm(make(3))
    @test nbuilds[] == 2

    # padding invariance holds for a layer with sound masks, and is reported when it does not
    chk = check_padding_invariance(bm, make(5); bucket=(N=24,))
    @test chk.ok && chk.bucket == (N=24,) && chk.maxabs.pooled < 1.0f-5
    leaky = LeakyDense(Lux.Dense(4 => _H, tanh))
    psl, stl = Lux.setup(rng, leaky)
    function build_leaky(padded, bucket)
        ct = (; h=dev(zeros(Float32, _H, size(padded.x, 2))), pooled=dev(zeros(Float32, _H)))
        return CompiledHLOModule(leaky, dev(padded), dev(psl), dev(stl), ct; active=(:x,), compile_backward=false)
    end
    bl = BucketedModel(build_leaky, psl, stl; spec, ladder)
    bad = check_padding_invariance(bl, make(5); bucket=(N=8,))
    @test !bad.ok && :pooled in bad.mismatched              # the pooled sum counts padded columns
    # by default an input already on a rung is still padded, into the rung above
    onrung = check_padding_invariance(bl, make(8))
    @test onrung.bucket == (N=16,) && !onrung.ok

    # nested outputs and scalars are compared too, and comparing nothing is not a pass
    nested(m, ps, st, x) = (o = first(m(dev(x), ps, st)); (; structure=(; o.pooled), n=sum(size(x.mask))))
    nothing_(m, ps, st, x) = (; note=nothing)
    bn = BucketedModel(build_leaky, psl, stl; spec=PadSpec(inputs=_SPEC.inputs), ladder, run=nested)
    chkn = check_padding_invariance(bn, make(5))
    @test !chkn.ok && chkn.mismatched == (:structure, :n) && chkn.maxabs.n == 3
    be = BucketedModel(build, ps, st; spec, ladder, run=nothing_)
    @test !check_padding_invariance(be, make(5)).ok

    # the default `run` moves inputs with the model's `dev`, and rejects keywords it would ignore
    moved = Ref(0)
    counting(x) = (haskey(x, :mask) && (moved[] += 1); dev(x))
    bc = BucketedModel(build, ps, st; spec, ladder, dev=counting)
    bc(make(5))
    @test moved[] == 1
    @test_throws MethodError bc(make(5); num_recycles=3)

    # the same results through the other two ways of saying how to pad
    pad_f(x, b) = pad_inputs(spec, x, b)
    unpad_f(o, r) = unpad_outputs(spec, o, r)
    dims_f(x) = real_dims(spec, x)
    bu = BucketedModel(build, ps, st; pad=pad_f, unpad=unpad_f, dims=dims_f, ladder)
    inputs = make(6)
    @test Array(bu(inputs).pooled) ≈ Array(bm(inputs).pooled)

    br = BucketedModel(build, ps, st; name=:masked_dense_test, ladder)
    @test Array(br(inputs).pooled) ≈ Array(bm(inputs).pooled)
    # partial user functions override the registered spec per piece
    bp = BucketedModel(build, ps, st; name=:masked_dense_test, dims=dims_f, ladder)
    @test Array(bp(inputs).pooled) ≈ Array(bm(inputs).pooled)

    # nothing to pad with is an error that says how to fix it
    err = try
        BucketedModel(build, ps, st)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("PadSpec", err.msg) && occursin("pad_spec", err.msg)
    @test_throws ArgumentError BucketedModel(build, ps, st; name=:no_such_model_registered)
    @test_throws ArgumentError BucketedModel(build, ps, st; pad=pad_f)        # unpad and dims still missing

    # a declared bucket is built (not a new size invented), and warm! compiles ahead of use
    nbuilds[] = 0
    bd = BucketedModel(build, ps, st; spec, ladder, buckets=[(N=16,)])
    @test declared_buckets(bd) == [(N=16,)] && isempty(built_buckets(bd))
    bd(make(10))
    @test built_buckets(bd) == [(N=16,)] && isempty(declared_buckets(bd)) && nbuilds[] == 1
    bw = BucketedModel(build, ps, st; spec, ladder, template=make(4))
    warm!(bw, (N=8,), (N=32,))
    @test sort(built_buckets(bw); by=b -> b.N) == [(N=8,), (N=32,)]
    @test_throws ArgumentError warm!(BucketedModel(build, ps, st; spec, ladder), (N=8,))   # no template yet
end

@testset "save_buckets / load_buckets" begin
    rng = Random.Xoshiro(11)
    dev = Lux.reactant_device()
    layer = MaskedDense(Lux.Dense(4 => _H, tanh))
    ps, st = Lux.setup(rng, layer)
    nbuilds = Ref(0)
    function build(padded, bucket)
        nbuilds[] += 1
        n = size(padded.x, 2)
        ct = (; h=dev(zeros(Float32, _H, n)), pooled=dev(zeros(Float32, _H)))
        return CompiledHLOModule(layer, dev(padded), dev(ps), dev(st), ct; active=(:x,), compile_backward=false)
    end
    make(n) = (x=randn(rng, Float32, 4, n), mask=fill(true, n))
    ladder = ShapeLadder(step=(N=8,), growth=2.0, max_waste=3.0, cost_exponent=1.5)
    bm = BucketedModel(build, ps, st; name=:masked_dense_test, ladder, buckets=[(N=64,)])
    bm(make(5)); bm(make(20))                                   # builds (N=8,) and (N=24,)... as the ladder chooses
    saved_built = sort(built_buckets(bm); by=b -> b.N)

    mktempdir() do dir
        path = joinpath(dir, "sub", "buckets.toml")
        @test save_buckets(path, bm) == path && isfile(path)
        doc = TOML.parsefile(path)
        @test doc["name"] == "masked_dense_test" && doc["format"] == "1"
        @test length(doc["bucket"]) == length(saved_built) + 1

        # a new session: same builder/ps/st, the saved sizes come back declared, nothing compiled yet
        nbuilds[] = 0
        bn = load_buckets(path, build, ps, st)
        @test isempty(built_buckets(bn)) && nbuilds[] == 0
        @test sort(declared_buckets(bn); by=b -> b.N) == sort([saved_built; [(N=64,)]]; by=b -> b.N)
        @test bn.ladder.step == (N=8,) && bn.ladder.growth == 2.0 && bn.ladder.cost_exponent == 1.5
        @test bn.name == :masked_dense_test
        # an input is run in a SAVED bucket (compiled on first use), not in a freshly invented size
        inputs = make(6)
        out = bn(inputs)
        @test nbuilds[] == 1 && length(built_buckets(bn)) == 1 && only(built_buckets(bn)) in saved_built
        @test maximum(abs.(Array(out.pooled) .- first(layer(inputs, ps, st)).pooled)) < 1.0f-5
        bn(make(7))
        @test nbuilds[] == 1                                          # reused

        # warm = true compiles the saved set up front (needs a template to pad)
        nbuilds[] = 0
        bw = load_buckets(path, build, ps, st; warm=true, template=make(4))
        @test nbuilds[] == length(saved_built) + 1 && isempty(declared_buckets(bw))
        @test_throws ArgumentError load_buckets(path, build, ps, st; warm=true)

        # an explicit keyword beats the saved one, and a foreign format version is refused clearly
        @test load_buckets(path, build, ps, st; ladder=ShapeLadder(step=4)).ladder.step == 4
        bad = joinpath(dir, "bad.toml")
        write(bad, "format = \"999\"\n")
        @test_throws ArgumentError load_buckets(bad, build, ps, st)
    end
end
