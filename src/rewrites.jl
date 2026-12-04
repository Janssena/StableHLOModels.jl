# Differentiability rewrites for exported StableHLO
#
# Text-level rewrites that make common non-differentiable-by-Enzyme ops differentiable. The forward
# program computes the same values, but it is a different module: each sort or top-k is replaced by
# a sort of an index permutation plus a gather. They run when a `StableHLOSource` is constructed (by
# default for a bundle, on request for text), never on the files on disk, and each rewrite is a no-op
# when its pattern is absent.
#
# Why a rewrite and not a custom derivative: Reactant differentiates the traced MLIR with Enzyme-MLIR,
# and the rule for each `stablehlo` op lives in that C++ library (EnzymeXLA). There is no hook from
# Julia for registering a rule for an op inside an imported module (`EnzymeRules` only reaches Julia
# functions, and an imported module is opaque to them). The one place to fix `stablehlo.sort` properly
# is upstream; until then the program is reshaped into something Enzyme already differentiates.
#
# Enzyme's reverse rule for `stablehlo.sort` emits invalid IR, and torchax lowers `torch.topk` to an
# opaque `stablehlo.composite "chlo.top_k"` (a sort) that it cannot see into. The true gradient of
# sort/topk flows only through the selected VALUES and is a scatter back to their source positions. So the sort is made to produce
# ONLY its integer permutation (which Enzyme treats as inactive) and the values are recomputed as
# `gather(operand, permutation)`, whose adjoint IS that scatter.
#
#   * `rewrite_sort` handles every single-operand float `stablehlo.sort`, along any axis, any rank and any
#     comparator: the original op and its comparator are kept verbatim, with an iota operand riding along.
#   * `rewrite_topk` handles every `chlo.top_k` composite: a descending sort of the last axis, then the first `k`.
#
# Anything outside that (a multi-operand sort, a dtype other than f16/bf16/f32/f64, dynamic shapes) is left
# untouched with a warning, so a module that is only run forward still loads.

"""
    rewrite_stablehlo(mlir::AbstractString; topk=true, sort=true) -> String

Apply the differentiability rewrites (see the notes in `src/rewrites.jl`) to exported StableHLO text.
Each is a no-op when the module does not contain its pattern, so this is safe to call on any module.
"""
function rewrite_stablehlo(mlir::AbstractString; topk::Bool=true, sort::Bool=true)
    out = String(mlir)
    topk && (out = rewrite_topk(out))
    sort && (out = rewrite_sort(out))
    return out
end

# Index of the `}` matching the `{` at byte `i`, skipping string literals; `nothing` if unbalanced.
function _match_brace(s::String, i::Int)
    depth, instr, j = 0, false, i
    while j <= lastindex(s)
        c = s[j]
        if instr
            c == '\\' ? (j = nextind(s, j)) : (c == '"' && (instr = false))
        elseif c == '"'
            instr = true
        elseif c == '{'
            depth += 1
        elseif c == '}'
            depth -= 1
            depth == 0 && return j
        end
        j = nextind(s, j)
    end
    return nothing
end

const _FLOAT_TENSOR = r"^tensor<((?:\d+x)*)(f16|bf16|f32|f64)>$"

# "tensor<2x3xf32>" → ([2, 3], "f32"); `nothing` for anything else (integer, dynamic, scalar, …).
function _parse_float_tensor(t::AbstractString)
    m = match(_FLOAT_TENSOR, strip(t))
    isnothing(m) && return nothing
    isempty(m[1]) && return nothing
    return parse.(Int, split(rstrip(m[1], 'x'), 'x')), String(m[2])
end

_tensor(dims, elt) = "tensor<" * join(dims, 'x') * "x" * elt * ">"

# `stablehlo.gather` attributes for `take_along_axis(x, idx, axis)` on a rank-`rank` operand, where
# `idx` has the shape of the result with a trailing index-vector dimension of size 1.
function _gather_attrs(rank::Int, axis::Int)
    batch = join((d for d in 0:rank-1 if d != axis), ", ")
    return "<{dimension_numbers = #stablehlo.gather<offset_dims = [], " *
           "collapsed_slice_dims = [$axis], operand_batching_dims = [$batch], " *
           "start_indices_batching_dims = [$batch], start_index_map = [$axis], " *
           "index_vector_dim = $rank>, slice_sizes = array<i64: $(join(ones(Int, rank), ", "))>}>"
end

##### top_k

const _TOPK_PATTERN = r"(%[\w.$-]+):(\d+)\s*=\s*stablehlo\.composite\s+\"chlo\.top_k\"\s+(%[\w.$-]+(?:#\d+)?)\s*\{(?:[^{}]|\{[^{}]*\})*\}\s*:\s*\(([^)]*)\)\s*->\s*\(([^)]*)\)([^\n]*)"

"""
    rewrite_topk(mlir::String) -> String

Rewrite every `stablehlo.composite "chlo.top_k"` into a differentiable form. See `rewrite_stablehlo`.
"""
function rewrite_topk(mlir::String)
    helpers = Dict{String,String}()
    out = replace(mlir, _TOPK_PATTERN => function (s)
        m = match(_TOPK_PATTERN, s)
        res, nres, operand, intypes, outtypes, tail = m[1], m[2], m[3], m[4], m[5], m[6]
        parsed = _topk_signature(intypes, outtypes)
        if nres != "2" || parsed === nothing
            @warn "rewrite_topk: leaving a chlo.top_k unchanged (unsupported operand/result types); " *
                  "it will not differentiate" operand intypes outtypes maxlog = 1
            return s
        end
        dims, elt, k = parsed
        name = _topk_helper!(helpers, dims, elt, k)
        T, Tk, Tki = _tensor(dims, elt), _tensor([dims[1:end-1]; k], elt), _tensor([dims[1:end-1]; k], "i32")
        return "$res:2 = func.call @$name($operand) : ($T) -> ($Tk, $Tki)$tail"
    end)
    isempty(helpers) && return out
    # Inside the `module { }` wrapper when there is one; bare functions get the helpers after them, since the
    # last `}` is then a function's.
    occursin(r"^[ \t]*(?:builtin\.)?module\b"m, out) || return out * "\n" * join(values(helpers))
    lb = findlast('}', out)
    return out[1:lb-1] * join(values(helpers)) * out[lb:end]
end

# (dims, elt, k) when the composite is `(…xLxT) -> (…xkxT, …xkxi32)` over a float `T`, else `nothing`.
function _topk_signature(intypes, outtypes)
    inp = _parse_float_tensor(intypes)
    inp === nothing && return nothing
    dims, elt = inp
    ts = [String(t.match) for t in eachmatch(r"tensor<[^>]*>", outtypes)]
    length(ts) == 2 || return nothing
    vals = _parse_float_tensor(ts[1])
    vals === nothing && return nothing
    vdims, velt = vals
    (velt == elt && vdims[1:end-1] == dims[1:end-1] && vdims[end] <= dims[end]) || return nothing
    ts[2] == _tensor(vdims, "i32") || return nothing
    return dims, elt, vdims[end]
end

# One helper function per (shape, dtype, k), defined once however many call sites share it.
function _topk_helper!(helpers::Dict{String,String}, dims, elt, k)
    name = "topk_grad_safe_$(join(dims, '_'))_$(elt)_k$(k)"
    haskey(helpers, name) && return name
    r = length(dims)
    T, Ti = _tensor(dims, elt), _tensor(dims, "i32")
    Tk, Tki = _tensor([dims[1:end-1]; k], elt), _tensor([dims[1:end-1]; k], "i32")
    Tkr = "tensor<$(join([dims[1:end-1]; k; 1], 'x'))xi32>"
    # Sort the whole last axis descending (stable, so ties keep the lowest index first), keep the first `k`.
    idx = k == dims[end] ? "%s#1" : "%kept"
    slice = k == dims[end] ? "" : """
    %kept = "stablehlo.slice"(%s#1) <{limit_indices = array<i64: $(join([dims[1:end-1]; k], ", "))>, start_indices = array<i64: $(join(zeros(Int, r), ", "))>, strides = array<i64: $(join(ones(Int, r), ", "))>}> : ($Ti) -> $Tki
"""
    helpers[name] = """
  func.func private @$name(%arg0: $T) -> ($Tk, $Tki) {
    %iota = stablehlo.iota dim = $(r - 1) : $Ti
    %s:2 = "stablehlo.sort"(%arg0, %iota) <{dimension = $(r - 1) : i64, is_stable = true}> ({
    ^bb0(%a: tensor<$elt>, %b: tensor<$elt>, %ai: tensor<i32>, %bi: tensor<i32>):
      %c = stablehlo.compare GT, %a, %b, TOTALORDER : (tensor<$elt>, tensor<$elt>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    }) : ($T, $Ti) -> ($T, $Ti)
$slice    %ridx = stablehlo.reshape $idx : ($Tki) -> $Tkr
    %vals = "stablehlo.gather"(%arg0, %ridx) $(_gather_attrs(r, r - 1)) : ($T, $Tkr) -> $Tk
    return %vals, $idx : $Tk, $Tki
  }
"""
    return name
end

# ── sort ────────────────────────────────────────────────────────────────────────────────────────

const _SORT_HEAD = r"(%[\w.$-]+)\s*=\s*\"stablehlo\.sort\"\(([^)]*)\)\s*(<\{[^{}]*\}>)?\s*\(\{"

"""
    rewrite_sort(mlir::String) -> String

Rewrite every single-operand float `stablehlo.sort` into a differentiable form, keeping its comparator. See
`rewrite_stablehlo`.
"""
function rewrite_sort(mlir::String)
    io = IOBuffer()
    pos, n = 1, 0
    while (m = match(_SORT_HEAD, mlir, pos)) !== nothing
        bopen = m.offset + ncodeunits(m.match) - 1             # the `{` of `({`
        bclose = _match_brace(mlir, bopen)
        bclose === nothing && break
        eol = something(findnext('\n', mlir, bclose), ncodeunits(mlir) + 1)
        write(io, SubString(mlir, pos, prevind(mlir, m.offset)))
        stop = prevind(mlir, eol)
        n += 1
        new = _rewrite_one_sort(m, SubString(mlir, bopen + 1, prevind(mlir, bclose)),
            SubString(mlir, nextind(mlir, bclose), stop), n)
        write(io, new === nothing ? SubString(mlir, m.offset, stop) : new)
        pos = eol
    end
    n == 0 && return mlir
    write(io, SubString(mlir, pos, lastindex(mlir)))
    return String(take!(io))
end

# The replacement text for one sort, or `nothing` to leave it as it is.
function _rewrite_one_sort(m::RegexMatch, body::AbstractString, rest::AbstractString, n::Int)
    res, operands, attrs = m[1], strip.(split(m[2], ',')), m[3]
    # Our own output (a bundle saved after rewriting is rewritten again on load): leave it, quietly.
    length(operands) == 2 && startswith(operands[2], "%_shlo_sort") && return nothing
    sig = match(r"^\s*\)\s*:\s*\(([^)]*)\)\s*->\s*\(?\s*(tensor<[^>]*>)\s*\)?(.*)$", rest)
    sig === nothing && return nothing
    intypes = strip.(split(sig[1], ", tensor"))
    intypes = [i == first(intypes) ? i : "tensor" * i for i in intypes]
    # Only a float sort is a problem: integer results are inactive for Enzyme already.
    any(t -> _parse_float_tensor(t) !== nothing, intypes) || return nothing
    if length(operands) != 1 || attrs === nothing || _parse_float_tensor(sig[2]) === nothing ||
       strip(sig[2]) != strip(only(intypes))
        @warn "rewrite_sort: leaving a stablehlo.sort unchanged (only a single-operand float sort is " *
              "supported); it will not differentiate" operands maxlog = 1
        return nothing
    end
    dm = match(r"dimension\s*=\s*(\d+)", attrs)
    hdr = match(r"\^bb0\(([^)]*)\)", body)
    (dm === nothing || hdr === nothing || count('%', hdr[1]) != 2) && return nothing
    dims, elt = _parse_float_tensor(only(intypes))
    axis, r = parse(Int, dm[1]), length(dims)
    axis < r || return nothing
    T, Ti = _tensor(dims, elt), _tensor(dims, "i32")
    Tri = "tensor<$(join([dims; 1], 'x'))xi32>"
    p = "%_shlo_sort$(n)"
    body2 = replace(body, r"\^bb0\(([^)]*)\)" =>
        SubstitutionString("^bb0(\\1, $(p)_ai: tensor<i32>, $(p)_bi: tensor<i32>)"); count=1)
    return """
$(p)_iota = stablehlo.iota dim = $axis : $Ti
    $(p)_s:2 = "stablehlo.sort"($(only(operands)), $(p)_iota) $attrs ({$body2}) : ($T, $Ti) -> ($T, $Ti)
    $(p)_ix = stablehlo.reshape $(p)_s#1 : ($Ti) -> $Tri
    $res = "stablehlo.gather"($(only(operands)), $(p)_ix) $(_gather_attrs(r, axis)) : ($T, $Tri) -> $T$(sig[3])"""
end
