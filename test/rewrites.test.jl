# The differentiability rewrites (`rewrite_sort`, `rewrite_topk`) on hand-written StableHLO of the shapes
# torchax emits, so this needs no Python. Text-level checks first, then gradients through Enzyme against
# the scatter a sort/topk gradient is supposed to be.

import StableHLOModels: Lux, Reactant
import Random
using Test, StableHLOModels, Enzyme

# `stablehlo.sort` of one float operand along `axis`, comparator `dir` (GT: descending), then scaled by `w`.
_sort_module(dims, axis; dir="GT", elt="f32") = begin
    T = "tensor<$(join(dims, 'x'))x$elt>"
    """
    module @m {
      func.func public @main(%arg0: $T, %arg1: $T) -> $T {
        %0 = "stablehlo.sort"(%arg0) <{dimension = $axis : i64, is_stable = true}> ({
        ^bb0(%a: tensor<$elt>, %b: tensor<$elt>):
          %c = stablehlo.compare $dir, %a, %b, TOTALORDER : (tensor<$elt>, tensor<$elt>) -> tensor<i1>
          stablehlo.return %c : tensor<i1>
        }) : ($T) -> $T
        %1 = stablehlo.multiply %0, %arg1 : $T
        return %1 : $T
      }
    }
    """
end

# `chlo.top_k` as torchax lowers it, then scaled by `w`. Two uses of one shape share a helper.
_topk_module(dims, k) = begin
    T = "tensor<$(join(dims, 'x'))xf32>"
    Tk = "tensor<$(join((dims[1:end-1]..., k), 'x'))xf32>"
    Tki = "tensor<$(join((dims[1:end-1]..., k), 'x'))xi32>"
    """
    module @m {
      func.func public @main(%arg0: $T, %arg1: $Tk) -> $Tk {
        %0:2 = stablehlo.composite "chlo.top_k" %arg0 {composite_attributes = {k = $k : i64}, decomposition = @chlo.top_k} : ($T) -> ($Tk, $Tki)
        %1 = stablehlo.multiply %0#0, %arg1 : $Tk
        return %1 : $Tk
      }
    }
    """
end

# Run forward and backward of `text` as a `CompiledHLOModule`; returns `(out, dx)` on the host.
function _run(text, x, w, ct)
    dev = Lux.reactant_device()
    src = StableHLOSource(text; inputs=(:x, :w), outputs=(:o,), rewrite=true)
    mk() = (; x=dev(copy(x)), w=dev(copy(w)))
    m = CompiledHLOModule(src, mk(), (;), (;), (; o=dev(copy(ct))))
    out, _ = forward(m, mk(), (;), (;))
    g = backward(m, mk(), (;), (;), (; o=dev(copy(ct))))
    return Array(out.o), Array(g.dinputs.x)
end

# Reference: `values = take_along_axis(x, perm)` with `perm` the descending order along `axis`.
function _ref(x, w, ct, axis, k=size(x, axis); rev=true)
    perm = mapslices(v -> sortperm(v; rev, alg=MergeSort), x; dims=axis)
    perm = selectdim(perm, axis, 1:k)
    vals = similar(x, size(perm))
    dx = zero(x)
    for I in CartesianIndices(perm)
        J = Base.setindex(Tuple(I), perm[I], axis)
        vals[I] = x[J...]
        dx[J...] += ct[I] * w[I]
    end
    return vals .* w, dx
end

@testset "rewrite_sort text" begin
    txt = _sort_module((3, 4), 1)
    out = StableHLOModels.rewrite_sort(txt)
    @test occursin("stablehlo.gather", out) && occursin("stablehlo.iota", out)
    @test occursin("^bb0(%a: tensor<f32>, %b: tensor<f32>, %_shlo_sort1_ai", out)   # comparator kept
    @test StableHLOModels.rewrite_sort(out) == out                                    # idempotent, and quiet about it
    @test StableHLOModels.rewrite_sort("module {}") == "module {}"
    # a module with several sorts has every one rewritten, with distinct names
    two = replace(txt, "    return %1 : tensor<3x4xf32>" => """
        %2 = "stablehlo.sort"(%1) <{dimension = 1 : i64, is_stable = true}> ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %c = stablehlo.compare LT, %a, %b, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
          stablehlo.return %c : tensor<i1>
        }) : (tensor<3x4xf32>) -> tensor<3x4xf32>
        return %2 : tensor<3x4xf32>""")
    r2 = StableHLOModels.rewrite_sort(two)
    @test count("\"stablehlo.gather\"", r2) == 2 && occursin("%_shlo_sort2_iota", r2)
    # integer sorts and multi-operand sorts are left alone
    isrt = _sort_module((4,), 0; elt="i32")
    @test StableHLOModels.rewrite_sort(isrt) == isrt
end

@testset "rewrite_topk text" begin
    out = StableHLOModels.rewrite_topk(_topk_module((2, 5), 5))
    @test occursin("func.call @topk_grad_safe_2_5_f32_k5", out)
    @test !occursin("chlo.top_k\"", out)
    # operand `%0#0`, a nested loc and two call sites of one shape: one helper, both calls rewritten
    two = replace(_topk_module((2, 5), 5), "%1 = stablehlo.multiply" => """
        %9:2 = stablehlo.composite "chlo.top_k" %0#0 {composite_attributes = {k = 5 : i64}, decomposition = @chlo.top_k} : (tensor<2x5xf32>) -> (tensor<2x5xf32>, tensor<2x5xi32>) loc("t"("f.py":1:2))
        %1 = stablehlo.multiply""")
    r = StableHLOModels.rewrite_topk(two)
    @test count("func.call @topk_grad_safe_2_5_f32_k5", r) == 2
    @test count("func.func private @topk_grad_safe_2_5_f32_k5", r) == 1
    @test occursin("loc(\"t\"(\"f.py\":1:2))", r)
end

@testset "sort gradients" begin
    rng = Random.Xoshiro(7)
    for (dims, axis) in (((3, 5), 1), ((2, 3, 4), 2), ((6,), 0))
        x, w, ct = randn(rng, Float32, dims...), randn(rng, Float32, dims...), randn(rng, Float32, dims...)
        # `axis` is 0-based in StableHLO
        out, dx = _run(_sort_module(dims, axis), x, w, ct)
        vals, dxref = _ref(x, w, ct, axis + 1)
        @test out ≈ vals
        @test dx ≈ dxref
    end
    # an ascending comparator keeps its direction
    x, w, ct = randn(rng, Float32, 3, 4), randn(rng, Float32, 3, 4), randn(rng, Float32, 3, 4)
    out, dx = _run(_sort_module((3, 4), 1; dir="LT"), x, w, ct)
    vals, dxref = _ref(x, w, ct, 2; rev=false)
    @test out ≈ vals && dx ≈ dxref
end

@testset "topk in bare functions" begin
    # no `module { }` around them: the helper must not land inside `@main`
    bare = join(split(rstrip(_topk_module((2, 5), 3)), '\n')[2:end-1], '\n') * "\n"
    x, w, ct = Float32[1 5 2 4 3; 9 6 8 7 0], ones(Float32, 2, 3), ones(Float32, 2, 3)
    out, dx = _run(bare, x, w, ct)
    @test out == Float32[5 4 3; 9 8 7] && dx == Float32[0 1 0 1 1; 1 0 1 1 0]
end

@testset "topk gradients" begin
    rng = Random.Xoshiro(11)
    for (dims, k) in (((2, 5), 5), ((2, 5), 3), ((1, 3, 4), 4), ((6,), 2))
        x = randn(rng, Float32, dims...)
        kd = (dims[1:end-1]..., k)
        w, ct = randn(rng, Float32, kd...), randn(rng, Float32, kd...)
        out, dx = _run(_topk_module(dims, k), x, w, ct)
        vals, dxref = _ref(x, w, ct, length(dims), k)
        @test out ≈ vals
        @test dx ≈ dxref
    end
end
