# Importing StableHLO authored elsewhere: `StableHLOSource` and the compiled types that accept it.
#
# The fixtures in `fixtures/` are hand-written StableHLO of the shape the Python exporters emit
# (weights first, then inputs; torch `[out, in]` weight layout), so this needs no Python. The
# oracle is plain Julia on host arrays. Parity against real PyTorch/JAX output lives in `python/`.

import StableHLOModels: Lux, Reactant
import Random
using Test, StableHLOModels, Enzyme

const _FIX = joinpath(@__DIR__, "fixtures")
_mlir(name) = read(joinpath(_FIX, name), String)
_relerr(a, b) = maximum(abs.(Array(a) .- Array(b))) / max(maximum(abs.(Array(b))), 1.0f-8)

@testset "signature parsing" begin
    src = StableHLOSource(_mlir("linear_relu.mlir");
        weights=("fc.weight", "fc.bias"), inputs=(:x,), outputs=(:y,))
    @test [a.name for a in src.args] == ["fc.weight", "fc.bias", "x"]
    @test [a.role for a in src.args] == [:weight, :weight, :input]
    @test src.args[1].shape == (5, 10) && src.args[1].dtype === Float32
    @test src.args[3].shape == (3, 10)
    @test output_keys(src) == (:y,)
    @test output_shapes(src) == (; y=(3, 5))

    # defaults when nothing is named
    d = StableHLOSource(_mlir("residual_block.mlir"); weights=("w", "b"))
    @test [a.name for a in d.args] == ["w", "b", "input0"]
    @test output_keys(d) == (:out0,)

    @test_throws ArgumentError StableHLOSource(_mlir("linear_relu.mlir"); weights=("a", "b", "c", "d"))
    @test_throws ArgumentError StableHLOSource(_mlir("linear_relu.mlir"); weights=("a", "b"), inputs=(:x, :y))
    @test_throws ArgumentError StableHLOSource("not mlir and not a path")
    # a path to a .mlir file works too
    @test StableHLOSource(joinpath(_FIX, "linear_relu.mlir"); weights=("a", "b")) isa StableHLOSource
end

@testset "params and bundles" begin
    rng = Random.Xoshiro(42)
    w = Dict("blocks.block_1.fc.weight" => randn(rng, Float32, 8, 8),
             "blocks.block_1.fc.bias" => randn(rng, Float32, 8),
             "blocks.block_2.fc.weight" => randn(rng, Float32, 8, 8),
             "head.0.scale" => randn(rng, Float32, 3))
    ps, st = load_params(w)
    @test ps.blocks.block_2.fc.weight == w["blocks.block_2.fc.weight"]
    @test getproperty(ps.head, Symbol("0")).scale == w["head.0.scale"]
    @test keys(st.blocks) == keys(ps.blocks)
    @test_throws ArgumentError load_params(Dict("a" => ones(Float32, 2), "a.b" => ones(Float32, 2)))

    src = StableHLOSource(_mlir("residual_block.mlir");
        weights=("fc.weight", "fc.bias"), inputs=(:x,), outputs=(:x,))
    mktempdir() do dir
        out = joinpath(dir, "block.stablehlo")
        wblock = Dict("fc.weight" => w["blocks.block_1.fc.weight"], "fc.bias" => w["blocks.block_1.fc.bias"])
        save_stablehlo(out, src, wblock; exporter=Dict("tool" => "test"))
        @test_throws ArgumentError save_stablehlo(out, src, wblock)
        save_stablehlo(out, src, wblock; force=true)

        # a failing overwrite leaves the old bundle as it was, and nothing next to it
        snapshot() = Dict(f => read(joinpath(out, f)) for f in readdir(out))
        before = snapshot()
        @test_throws Exception save_stablehlo(out, src, Dict("fc.weight" => ["not a tensor"]); force=true)
        @test snapshot() == before && readdir(dir) == ["block.stablehlo"]
        # a trailing separator names the same bundle
        save_stablehlo(out * "/", src, wblock; force=true)
        @test snapshot() == before && readdir(dir) == ["block.stablehlo"]

        back = StableHLOSource(out)
        @test back.text == StableHLOModels.rewrite_stablehlo(src.text)   # a bundle applies the rewrites
        @test back.args == src.args && back.results == src.results
        ps2, _ = load_params(back)
        @test ps2.fc.weight == wblock["fc.weight"]

        @test_throws ArgumentError load_params(src)            # text source: no weights file
        @test_throws ArgumentError StableHLOSource(dirname(out))   # a directory with no manifest
    end
end

@testset "rewrites are no-ops without their patterns" begin
    t = _mlir("linear_relu.mlir")
    @test rewrite_stablehlo(t) == t
end

@testset "CompiledHLOModule from a source" begin
    dev = Lux.reactant_device()
    rng = Random.Xoshiro(42)
    W, b = randn(rng, Float32, 5, 10), randn(rng, Float32, 5)
    x = randn(rng, Float32, 3, 10)
    ctv = randn(rng, Float32, 3, 5)

    src = StableHLOSource(_mlir("linear_relu.mlir");
        weights=("fc.weight", "fc.bias"), inputs=(:x,), outputs=(:y,))
    ps, st = load_params(Dict("fc.weight" => W, "fc.bias" => b); dev)
    fresh() = (; x=dev(copy(x)))     # inputs may be donated: build them anew for every call
    ct() = (; y=dev(copy(ctv)))

    m = CompiledHLOModule(src, fresh(), ps, st, ct())
    @test output_keys(m) == (:y,)
    @test active_keys(m) == (:x,)

    pre = x * W' .+ b'
    y_ref = max.(pre, 0f0)
    out, _ = forward(m, fresh(), ps, st)
    @test _relerr(out.y, y_ref) < 1.0f-5

    g = backward(m, fresh(), ps, st, ct())
    mask = pre .> 0
    δ = ctv .* mask
    @test _relerr(g.dinputs.x, δ * W) < 1.0f-5
    @test _relerr(g.dps.fc.weight, δ' * x) < 1.0f-5
    @test _relerr(g.dps.fc.bias, vec(sum(δ; dims=1))) < 1.0f-5

    @testset "forward-only build, then upgrade" begin
        mf = CompiledHLOModule(src, fresh(), ps, st, ct(); compile_backward=false)
        @test_throws ArgumentError backward(mf, fresh(), ps, st, ct())
        mu = compile_backward(mf, fresh(), ps, st, ct())
        @test _relerr(backward(mu, fresh(), ps, st, ct()).dinputs.x, δ * W) < 1.0f-5
    end

    @testset "prototype checks name the offending argument" begin
        @test_throws ArgumentError CompiledHLOModule(src, (; z=dev(x)), ps, st, ct())
        @test_throws ArgumentError CompiledHLOModule(src, (; x=dev(x[1:2, :])), ps, st, ct())
        @test_throws ArgumentError CompiledHLOModule(src, (; x=dev(Float64.(x))), ps, st, ct())
        @test_throws ArgumentError CompiledHLOModule(src, dev(x), ps, st, ct())
        bad_ps, bad_st = load_params(Dict("fc.weight" => W); dev)
        @test_throws ArgumentError CompiledHLOModule(src, fresh(), bad_ps, bad_st, ct())
    end

    @testset "as an entry of a CompiledHLOModel" begin
        model = CompiledHLOModel(:lin => m)
        pm = (; lin=ps)
        sm = (; lin=st)
        o, _ = model(fresh(), pm, sm)
        @test _relerr(o.y, y_ref) < 1.0f-5
    end
end

@testset "CompiledHLOStack from a source" begin
    dev = Lux.reactant_device()
    rng = Random.Xoshiro(7)
    depth = 4
    x = randn(rng, Float32, 4, 8)
    ctv = randn(rng, Float32, 4, 8)
    Ws = [0.3f0 .* randn(rng, Float32, 8, 8) for _ in 1:depth]
    bs = [0.1f0 .* randn(rng, Float32, 8) for _ in 1:depth]

    weights = Dict{String,Array}()
    for i in 1:depth
        weights["blocks.block_$i.fc.weight"] = Ws[i]
        weights["blocks.block_$i.fc.bias"] = bs[i]
    end
    ps, st = load_params(weights; dev)

    # host oracle: the same stack in plain Julia, with the backward pass derived by hand
    # (h' = h + tanh(h Wᵀ + b)  ⇒  da = g ⊙ (1 − tanh²),  dW = daᵀ h,  db = Σ da,  dh = g + da W)
    hs = [x]
    for i in 1:depth
        push!(hs, hs[end] .+ tanh.(hs[end] * Ws[i]' .+ bs[i]'))
    end
    y_ref = hs[end]
    g = ctv
    dWs, dbs = similar(Ws), similar(bs)
    for i in depth:-1:1
        t = tanh.(hs[i] * Ws[i]' .+ bs[i]')
        da = g .* (1 .- t .^ 2)
        dWs[i], dbs[i] = da' * hs[i], vec(sum(da; dims=1))
        g = g .+ da * Ws[i]
    end
    ref = (g, dWs, dbs)

    fresh() = (; x=dev(copy(x)))
    ct() = (; x=dev(copy(ctv)))

    @testset "chunk_size = 1, unprefixed block weights" begin
        src = StableHLOSource(_mlir("residual_block.mlir");
            weights=("fc.weight", "fc.bias"), inputs=(:x,), outputs=(:x,))
        s = CompiledHLOStack(src, fresh(), ps, st, ct(); depth)
        @test chunk_size(s) == 1
        out, _ = forward(s, fresh(), ps, st)
        @test _relerr(out.x, y_ref) < 1.0f-4
        g = backward(s, fresh(), ps, st, ct())
        @test _relerr(g.dinputs.x, ref[1]) < 1.0f-4
        for i in 1:depth
            blk = getproperty(g.dps.blocks, Symbol("block_", i))
            @test _relerr(blk.fc.weight, ref[2][i]) < 1.0f-4
            @test _relerr(blk.fc.bias, ref[3][i]) < 1.0f-4
        end
    end

    @testset "chunk_size = 2 from a two-block module" begin
        src2 = StableHLOSource(_mlir("residual_block2.mlir");
            weights=("block_1.fc.weight", "block_1.fc.bias", "block_2.fc.weight", "block_2.fc.bias"),
            inputs=(:x,), outputs=(:x,))
        s2 = CompiledHLOStack(src2, fresh(), ps, st, ct(); depth, chunk_size=2)
        @test chunk_size(s2) == 2
        out, _ = forward(s2, fresh(), ps, st)
        @test _relerr(out.x, y_ref) < 1.0f-4
        g = backward(s2, fresh(), ps, st, ct())
        @test _relerr(g.dinputs.x, ref[1]) < 1.0f-4
    end

    @testset "chunk_size = 2 rejects unprefixed names" begin
        src = StableHLOSource(_mlir("residual_block2.mlir");
            weights=("fc.weight", "fc.bias", "fc2.weight", "fc2.bias"), inputs=(:x,), outputs=(:x,))
        @test_throws ArgumentError CompiledHLOStack(src, fresh(), ps, st, ct(); depth, chunk_size=2)
    end
end

# Bundles written by the Python exporter (torch.export + torchax) from real PyTorch modules. Each
# carries PyTorch's own output and gradients in ref.safetensors, so this checks parity against
# PyTorch itself without running it (regenerate with test/python/make_fixtures.py).
import StableHLOModels: SafeTensors

@testset "PyTorch fixtures" begin
    dev = Lux.reactant_device()
    _refs(dir) = Dict(k => Array(v) for (k, v) in SafeTensors.load_safetensors(joinpath(dir, "ref.safetensors")))

    @testset "exported block" begin
        dir = joinpath(_FIX, "torch_block.stablehlo")
        src = StableHLOSource(dir)
        ref = _refs(dir)
        @test [a.name for a in src.args if a.role === :input] == ["x"]
        ps, st = load_params(src; dev)
        fresh() = (; x=dev(copy(ref["x"])))
        ct() = (; x=dev(copy(ref["ct"])))

        m = CompiledHLOModule(src, fresh(), ps, st, ct())
        out, _ = forward(m, fresh(), ps, st)
        @test _relerr(out.x, ref["y"]) < 1.0f-4

        g = backward(m, fresh(), ps, st, ct())
        @test _relerr(g.dinputs.x, ref["dx"]) < 1.0f-3
        for (path, name) in ((g.dps.fc1.weight, "fc1.weight"), (g.dps.fc1.bias, "fc1.bias"),
                             (g.dps.fc2.weight, "fc2.weight"), (g.dps.norm.weight, "norm.weight"),
                             (g.dps.norm.bias, "norm.bias"))
            @test _relerr(path, ref["d." * name]) < 1.0f-3
        end
    end

    @testset "exported block replayed as a 3-deep stack" begin
        dir = joinpath(_FIX, "torch_stack.stablehlo")
        src = StableHLOSource(dir)
        ref = _refs(dir)
        ps, st = load_params(src; dev)
        @test keys(ps.blocks) == (:block_1, :block_2, :block_3)
        fresh() = (; x=dev(copy(ref["x"])))
        ct() = (; x=dev(copy(ref["ct"])))

        s = CompiledHLOStack(src, fresh(), ps, st, ct(); depth=3)
        out, _ = forward(s, fresh(), ps, st)
        @test _relerr(out.x, ref["y"]) < 1.0f-4

        g = backward(s, fresh(), ps, st, ct())
        @test _relerr(g.dinputs.x, ref["dx"]) < 1.0f-3
        for i in 1:3
            blk = getproperty(g.dps.blocks, Symbol("block_", i))
            @test _relerr(blk.fc1.weight, ref["d.blocks.block_$i.fc1.weight"]) < 1.0f-3
            @test _relerr(blk.norm.bias, ref["d.blocks.block_$i.norm.bias"]) < 1.0f-3
        end
    end
end

# ── entry function and nesting ──────────────────────────────────────────────────────────────────
@testset "func selects the entry function" begin
    dev = Lux.reactant_device()
    text = """
    module @m {
      func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
        %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
        return %0 : tensor<4xf32>
      }
      func.func private @other(%arg0: tensor<4xf32>) -> tensor<4xf32> {
        %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
        return %0 : tensor<4xf32>
      }
    }
    """
    x = Float32[1, 2, 3, 4]
    for (fn, expect) in (("main", 2 .* x), ("other", x .^ 2))
        src = StableHLOSource(text; inputs=(:x,), outputs=(:y,), func=fn)
        m = CompiledHLOModule(src, (; x=dev(copy(x))), (;), (;), (; y=dev(zeros(Float32, 4))))
        out, _ = forward(m, (; x=dev(copy(x))), (;), (;))
        @test Array(out.y) ≈ expect
    end
end

@testset "a CompiledHLOModel nests" begin
    dev = Lux.reactant_device()
    stage(op) = """
    module @m {
      func.func public @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
        %c = stablehlo.constant dense<1.0> : tensor<3xf32>
        %0 = stablehlo.$op %arg0, %c : tensor<3xf32>
        return %0 : tensor<3xf32>
      }
    }
    """
    x = Float32[1, 2, 3]
    # Each entry is compiled against the carry it will be handed, not only the keys it reads.
    mk(op, i, o, proto) = CompiledHLOModule(StableHLOSource(stage(op); inputs=(i,), outputs=(o,)),
        proto, (;), (;), NamedTuple{(o,)}((dev(zeros(Float32, 3)),)))
    inner = CompiledHLOModel(:s2 => mk("add", :a, :b, (; x=dev(copy(x)), a=dev(copy(x)))))
    outer = CompiledHLOModel(:s1 => mk("multiply", :x, :a, (; x=dev(copy(x)))), :inner => inner)
    ps, st = (; s1=(;), inner=(; s2=(;))), (; s1=(;), inner=(; s2=(;)))
    out, _ = outer((; x=dev(copy(x))), ps, st)
    @test Array(out.b) ≈ x .+ 1
    g = backward(outer, (; x=dev(copy(x))), ps, st, (; b=dev(ones(Float32, 3))))
    @test Array(g.dinputs.x) ≈ ones(Float32, 3)       # d(x*1 + 1)/dx
end
