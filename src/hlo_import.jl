# A `StableHLOSource` is a StableHLO module (text) together with a description of its `main()`
# signature: which arguments are weights, which are inputs, and what the results are called.
# `CompiledHLOModule` and `CompiledHLOStack` accept one in place of a Lux layer, so everything built
# on them (`forward`, `backward`, chunked replay, checkpointing, `CompiledHLOModel`) works for
# models exported from PyTorch or JAX unchanged.
#
# Why a callable still exists underneath: `@compile` traces a Julia function and the VJP is
# `Enzyme.gradient` over it, and `Reactant.Ops.hlo_call` only works inside a trace. The constructors
# therefore turn the source into a private `_HLOCall` — the same role `_KeyAdapter` plays for
# plain-array I/O. It is never constructed by users.
#
# Layout convention: `Reactant.Ops.hlo_call` maps a Julia array of size `(d1, …, dn)` onto
# `tensor<d1x…xdn>` and keeps logical indexing, so a PyTorch tensor of shape `(d1, …, dn)` is passed as
# a Julia array of the SAME size with `A[i, j, …] == t[i-1, j-1, …]`, with no permutation. SafeTensors.jl
# already returns arrays in that form. Weights are never transposed inside the graph.

const SOURCE_FORMAT_VERSION = "1"

# numpy / manifest dtype names ↔ Julia types ↔ MLIR element types.
const _DTYPE_TABLE = (
    ("float16", "f16", Float16), ("float32", "f32", Float32), ("float64", "f64", Float64),
    ("int8", "i8", Int8), ("int16", "i16", Int16), ("int32", "i32", Int32), ("int64", "i64", Int64),
    ("uint8", "ui8", UInt8), ("uint16", "ui16", UInt16), ("uint32", "ui32", UInt32),
    ("uint64", "ui64", UInt64), ("bool", "i1", Bool),
)

function _dtype_from(name::AbstractString)
    for (n, m, T) in _DTYPE_TABLE
        (name == n || name == m) && return T
    end

    throw(ArgumentError(
        "unsupported element type $(repr(name)); supported: " *
        join((n for (n, _, _) in _DTYPE_TABLE), ", ")
    ))
end

_dtype_name(T::Type) = first(n for (n, _, S) in _DTYPE_TABLE if S === T)

"""
    HLOArg(name, role, dtype, shape)

One `main()` argument of a [`StableHLOSource`](@ref). `role` is `:weight` (looked up in `ps` under the
dot-separated `name`, e.g. `"fc.weight"` ↔ `ps.fc.weight`) or `:input` (looked up in the `inputs`
NamedTuple under `Symbol(name)`).
"""
struct HLOArg
    name::String
    role::Symbol
    dtype::DataType
    shape::Tuple{Vararg{Int}}
    function HLOArg(name, role::Symbol, dtype::DataType, shape)
        role in (:weight, :input) || throw(ArgumentError("role must be :weight or :input, got $(repr(role))"))
        return new(String(name), role, dtype, Tuple(Int.(shape)))
    end
end

"""
    HLOResult(name, dtype, shape)

One result of a [`StableHLOSource`](@ref)'s `main()`; `name` becomes the key of the output NamedTuple.
"""
struct HLOResult
    name::String
    dtype::DataType
    shape::Tuple{Vararg{Int}}
    HLOResult(name, dtype::DataType, shape) = new(String(name), dtype, Tuple(Int.(shape)))
end

Base.show(io::IO, a::HLOArg) = print(io, "HLOArg(", repr(a.name), ", :", a.role, ", ", a.dtype, ", ", a.shape, ")")
Base.show(io::IO, r::HLOResult) = print(io, "HLOResult(", repr(r.name), ", ", r.dtype, ", ", r.shape, ")")

"""
    StableHLOSource(path; rewrite = true)
    StableHLOSource(mlir::AbstractString; weights = (), inputs = nothing, outputs = nothing,
                    rewrite = false)

A StableHLO module plus its `main()` signature, ready to be handed to [`CompiledHLOModule`](@ref) or
[`CompiledHLOStack`](@ref) in place of a Lux layer.

The first form reads a bundle directory (`manifest.toml`, `module.mlir`, `weights.safetensors`), as
written by the exporters or [`save_stablehlo`](@ref). The second takes the module text directly and
reads shapes and element types from `main()`'s signature; `weights` names the leading arguments
(the exporters put weights first), `inputs` the remaining ones and `outputs` the results. A string
that names an existing directory is a bundle; one containing `func.func` is module text.

# Keyword Arguments
- `weights`: names of the weight arguments, in `main()` order. (default: none)
- `inputs`: names of the input arguments, in `main()` order. (default: `input0, input1, …`)
- `outputs`: names of the results. (default: `out0, out1, …`)
- `rewrite`: apply [`rewrite_stablehlo`](@ref) so the module differentiates under Enzyme. The forward
  program computes the same values but is not textually the same module: each sort or top-k gains an
  index permutation and a gather. Only `StableHLOSource.text` is rewritten; a bundle's `module.mlir`
  on disk is left as exported. Pass `rewrite = false` for a module that is only run forward.
  (default: `true` for a bundle, `false` for text)
- `func`: the entry function. (default: `"main"`)

# Example
```julia
src = StableHLOSource(read("linear_relu.mlir", String);
    weights = ("fc.weight", "fc.bias"), inputs = (:x,), outputs = (:y,)
)
ps, st = load_params(Dict("fc.weight" => W, "fc.bias" => b))
m = CompiledHLOModule(src, (; x), ps, st, (; y = zeros(Float32, 1, 5)); compile_backward = false)
```
"""
struct StableHLOSource
    text::String
    args::Vector{HLOArg}
    results::Vector{HLOResult}
    func::String
    dir::Union{Nothing,String}
    weights_file::Union{Nothing,String}
end

function StableHLOSource(s::AbstractString; weights=(), inputs=nothing, outputs=nothing,
    rewrite::Union{Nothing,Bool}=nothing, func::AbstractString="main")

    # Text first: module text is far too long to be a path, and `isdir` raises on one.
    if occursin("func.func", s)
        return _source_from_text(String(s), weights, inputs, outputs, something(rewrite, false), func)
    elseif isdir(s)
        return _source_from_bundle(s, something(rewrite, true))
    elseif isfile(s)
        return _source_from_text(read(s, String), weights, inputs, outputs, something(rewrite, false), func)
    end
    throw(ArgumentError("$(repr(first(s, 60))) is neither a bundle directory, a .mlir file nor StableHLO text"))
end

function _source_from_text(text, weights, inputs, outputs, rewrite, func)
    rewrite && (text = rewrite_stablehlo(text))
    argtypes, restypes = _main_signature(text, func)
    nw = length(weights)
    nw <= length(argtypes) || throw(ArgumentError(
        "$nw weight names given but $(func)() takes only $(length(argtypes)) arguments"
    ))
    ni = length(argtypes) - nw
    
    inames = isnothing(inputs) ? ["input$i" for i in 0:ni-1] : String[String(i) for i in inputs]
    if length(inames) !== ni 
        throw(ArgumentError(
            "$(func)() has $(length(argtypes)) arguments: $nw weight(s) + $ni input(s), " *
            "but $(length(inames)) input name(s) were given"
        ))
    end
    
    onames = isnothing(outputs) ? ["out$i" for i in 0:length(restypes)-1] : String[String(o) for o in outputs]
    if length(onames) !== length(restypes) 
        throw(ArgumentError(
            "$(func)() returns $(length(restypes)) result(s) but $(length(onames)) output name(s) were given"
        ))
    end

    # Comprehensions, not `String.(collect(weights))`: an empty tuple collects to a `Union{}` array, which
    # Lux's `Nil` broadcasting machinery claims.
    names = [String[String(w) for w in weights]; inames]
    roles = [fill(:weight, nw); fill(:input, ni)]
    args = [HLOArg(n, r, T, sh) for (n, r, (T, sh)) in zip(names, roles, argtypes)]
    results = [HLOResult(n, T, sh) for (n, (T, sh)) in zip(onames, restypes)]
    
    return StableHLOSource(text, args, results, String(func), nothing, nothing)
end

# "5x10xf32" → (Float32, (5, 10)); "f32" → (Float32, ()).
function _parse_tensor_type(body::AbstractString)
    parts = split(body, 'x')
    T = _dtype_from(strip(last(parts)))
    dims = parts[1:end-1]
    any(d -> !all(isdigit, d), dims) && throw(ArgumentError(
        "dynamic or symbolic shape in tensor<$body>; only static shapes are supported"
    ))
    
    return T, Tuple(parse.(Int, dims))
end

function _main_signature(text::String, func::AbstractString)
    m = match(Regex("func\\.func\\s+(?:public\\s+|private\\s+)?@" * func * "\\("), text)
    isnothing(m) && throw(ArgumentError("no `func.func @$func` in the module"))
    i = m.offset + ncodeunits(m.match)          # first byte after "("
    depth, j, instr = 1, i, false
    while depth > 0
        j <= ncodeunits(text) || throw(ArgumentError("unterminated argument list of @$func"))
        c = text[j]
        if c == '"'
            instr = !instr
        elseif !instr
            c == '(' && (depth += 1)
            c == ')' && (depth -= 1)
        end
        j = nextind(text, j)
    end
    argstr = text[i:prevind(text, prevind(text, j))]
    eol = something(findnext('\n', text, j), ncodeunits(text) + 1)
    rest = text[j:prevind(text, eol)]
    arrow = findfirst("->", rest)
    resstr = isnothing(arrow) ? "" : rest[last(arrow)+1:end]

    tensor = r"tensor<([^>,]*)"
    argtypes = [_parse_tensor_type(mm[1]) for mm in eachmatch(r"%\w+:\s*tensor<([^>,]*)", argstr)]
    restypes = [_parse_tensor_type(mm[1]) for mm in eachmatch(tensor, resstr)]
    
    return argtypes, restypes
end


function _source_from_bundle(dir::AbstractString, rewrite::Bool)
    f = joinpath(dir, "manifest.toml")
    isfile(f) || throw(ArgumentError(
        "$dir is not a StableHLO bundle: no manifest.toml. " *
        (isdir(dir) ? "It holds: " * join(readdir(dir), ", ") * "." : "It does not exist.")))
    man = TOML.parsefile(f)
    if get(man, "kind", nothing) !== "stablehlo_source" 
        throw(ArgumentError(
            "$dir is not a StableHLO bundle (manifest kind $(repr(get(man, "kind", nothing)))). " *
            "A `save_hlo` checkpoint is read with `load_hlo`."
        ))
    end
    
    v = get(man, "format_version", nothing)
    
    if v !== SOURCE_FORMAT_VERSION 
        throw(ArgumentError(
            "$dir was written in bundle format $(repr(v)); this StableHLOModels reads " *
            "$(repr(SOURCE_FORMAT_VERSION))."
        ))
    end

    text = read(joinpath(dir, get(man, "mlir", "module.mlir")), String)
    rewrite && (text = rewrite_stablehlo(text))
    args = [HLOArg(a["name"], Symbol(a["role"]), _dtype_from(a["dtype"]), a["shape"]) for a in man["args"]]
    results = [HLOResult(r["name"], _dtype_from(r["dtype"]), r["shape"]) for r in man["results"]]
    wfile = get(man, "weights", nothing)
    
    return StableHLOSource(text, args, results, get(man, "func", "main"), String(dir),
        isnothing(wfile) ? nothing : String(wfile))
end

"""
    save_stablehlo(dir, src::StableHLOSource, weights::AbstractDict; exporter = Dict(), force = false) -> dir

Write a bundle: `module.mlir`, `weights.safetensors` (`weights`: dot-joined name ⇒ array, in the
layout described in the notes at the top of `src/hlo_import.jl`) and `manifest.toml`. This is the
format the Python exporters write and [`StableHLOSource`](@ref) reads. `exporter` is free-form
provenance recorded in the manifest (tool and package versions).
"""
function save_stablehlo(dir::AbstractString, src::StableHLOSource, weights::AbstractDict;
    exporter::AbstractDict=Dict{String,Any}(), force::Bool=false)

    if isdir(dir) && !isempty(readdir(dir))
        force || throw(ArgumentError("$dir already exists and is not empty. Pass `force = true` to overwrite it."))
    end
    man =Dict{String,Any}(
        "format_version" => SOURCE_FORMAT_VERSION,
        "kind" => "stablehlo_source",
        "mlir" => "module.mlir",
        "weights" => "weights.safetensors",
        "func" => src.func,
        "exporter" => Dict{String,Any}(string(k) => string(v) for (k, v) in exporter),
        "args" => [Dict{String,Any}(
            "name" => a.name, "role" => String(a.role),
            "dtype" => _dtype_name(a.dtype), "shape" => collect(a.shape)
        ) for a in src.args],
        "results" => [Dict{String,Any}(
            "name" => r.name, "dtype" => _dtype_name(r.dtype),
            "shape" => collect(r.shape)
        ) for r in src.results],
    )
    # Written next to the destination and then swapped in, so a failure leaves an existing bundle as it was.
    target = abspath(dir)
    isempty(basename(target)) && (target = dirname(target))       # a trailing separator
    ispath(target) && (target = realpath(target))
    mkpath(dirname(target))
    tmp = string(target, ".tmp-", getpid(), "-", time_ns())
    mkdir(tmp)
    try
        write(joinpath(tmp, "module.mlir"), src.text)
        SafeTensors.serialize(joinpath(tmp, "weights.safetensors"),
            Dict{String,Array}(String(k) => collect(v) for (k, v) in weights))
        open(io -> TOML.print(io, man), joinpath(tmp, "manifest.toml"), "w")
        if isdir(target)
            old = tmp * ".old"
            mv(target, old)
            try
                mv(tmp, target)
            catch
                mv(old, target)
                rethrow()
            end
            rm(old; recursive=true)
        else
            mv(tmp, target)
        end
    finally
        rm(tmp; force=true, recursive=true)
    end
    return dir
end

function Base.show(io::IO, s::StableHLOSource)
    nw = count(a -> a.role === :weight, s.args)
    print(io, "StableHLOSource(@", s.func, "; ", nw, " weights, ", length(s.args) - nw,
        " inputs -> ", join((r.name for r in s.results), ", "), ")"
    )
end

"""
    output_keys(src::StableHLOSource) -> Tuple{Vararg{Symbol}}
    output_shapes(src::StableHLOSource) -> NamedTuple

The result names of the source, and their sizes.
"""
output_keys(s::StableHLOSource) = Tuple(Symbol(r.name) for r in s.results)
output_shapes(s::StableHLOSource) = NamedTuple{output_keys(s)}(Tuple(r.shape for r in s.results))

"""
    load_params(src::StableHLOSource; dev = identity) -> (ps, st)
    load_params(weights::AbstractDict; dev = identity) -> (ps, st)

The `ps` and `st` to hand the compiled types. `ps` is a nested NamedTuple built by splitting each
weight name on `.` (`"blocks.block_3.fc.weight"` ↔ `ps.blocks.block_3.fc.weight`; numeric parts
become symbols such as `Symbol("0")`). Every tensor in the bundle's weights file is loaded, not only
the ones `main()` consumes, so an exported block replayed by [`CompiledHLOStack`](@ref) gets the
whole stack's `blocks.block_i.*` weights. `st` mirrors `ps`'s nested structure with empty leaves:
an imported module has no state, but a stack requires `st` and `ps` to share their key layout.

`dev` moves the result to a device, e.g. `Lux.reactant_device()`.
"""
function load_params(src::StableHLOSource; dev=identity)
    (isnothing(src.dir) || isnothing(src.weights_file)) && throw(ArgumentError(
        "$(src) has no weights file; pass the weights explicitly with `load_params(::AbstractDict)`"
    ))
    return load_params(SafeTensors.load_safetensors(joinpath(src.dir, src.weights_file)); dev)
end

function load_params(weights::AbstractDict; dev=identity)
    ps = _unflatten(weights)
    return dev(ps), dev(_state_like(ps))
end

function _unflatten(d::AbstractDict)
    tree = Dict{Symbol,Any}()
    for (k, v) in d
        parts = Symbol.(split(String(k), '.'))
        node = tree
        for p in parts[1:end-1]
            node = get!(() -> Dict{Symbol,Any}(), node, p)
            node isa Dict || throw(ArgumentError("weight name $(repr(k)) conflicts with a tensor of the same prefix"))
        end
        haskey(node, last(parts)) && throw(ArgumentError("weight name $(repr(k)) conflicts with another weight"))
        node[last(parts)] = v isa AbstractArray ? Array(v) : v
    end
    return _freeze(tree)
end

function _freeze(d::Dict{Symbol,Any})
    ks = Tuple(sort!(collect(keys(d))))
    return NamedTuple{ks}(map(k -> _freeze(d[k]), ks))
end
_freeze(x) = x

# Empty-leaf mirror of `ps`: nested NamedTuples kept, array leaves dropped.
_state_like(nt::NamedTuple) = (
    ks = Tuple(k for k in keys(nt) if getfield(nt, k) isa NamedTuple);
    NamedTuple{ks}(map(k -> _state_like(getfield(nt, k)), ks))
)

# Module text lives in a registry keyed by its hash, and the callable carries only that hash as a
# TYPE parameter: it has no fields, so there is nothing for Reactant to try to trace (a `String`
# field would be one) and two sources with the same text share one callable type.
const _SOURCE_TEXT = Dict{UInt64,String}()

struct _W{P} end        # weight argument: `P` is the path into `ps`
struct _I{K} end        # input argument: `K` is the key in `inputs`

# `F` is the entry function's name, a type parameter for the same reason `H` is: no fields to trace.
struct _HLOCall{H,F,S<:Tuple,OK}
    slots::S
end

function _HLOCall(src::StableHLOSource; prefix::Tuple=())
    h = hash(src.text)
    old = get!(_SOURCE_TEXT, h, src.text)
    old == src.text || error("hash collision between two different StableHLO modules")
    slots = Tuple(a.role === :weight ?
        _W{(prefix..., Symbol.(split(a.name, '.'))...)}() : 
        _I{Symbol(a.name)}()
        for a in src.args
    )
    ok = output_keys(src)
    return _HLOCall{h,Symbol(src.func),typeof(slots),ok}(slots)
end

_slot_value(::_W{P}, inputs, ps) where {P} = _getpath(ps, P)
_slot_value(::_I{K}, inputs, ps) where {K} = getproperty(inputs, K)

function (c::_HLOCall{H,F,S,OK})(inputs::NamedTuple, ps, st) where {H,F,S,OK}
    args = map(s -> _slot_value(s, inputs, ps), c.slots)
    res = Reactant.Ops.hlo_call(_SOURCE_TEXT[H], args...; func_name=String(F))
    res = res isa Tuple ? res : (res,)
    return NamedTuple{OK}(res), st
end

_layer_name(::_HLOCall) = :StableHLOSource

function _check_source_prototypes(src::StableHLOSource, inputs, ps, prefix::Tuple)
    inputs isa NamedTuple || throw(ArgumentError(
        "a StableHLOSource takes its inputs as a NamedTuple keyed by argument name " *
        "($(join((a.name for a in src.args if a.role === :input), ", "))); got $(typeof(inputs))"))
    for a in src.args
        if a.role === :input
            haskey(inputs, Symbol(a.name)) || throw(ArgumentError(
                "input $(repr(a.name)) of the StableHLO module is missing from `inputs` " *
                "(has $(keys(inputs)))"
            ))
            x, where_ = getproperty(inputs, Symbol(a.name)), "input $(repr(a.name))"
        else
            path = (prefix..., Symbol.(split(a.name, '.'))...)
            x = try
                _getpath(ps, path)
            catch
                throw(ArgumentError(
                    "weight $(repr(a.name)) of the StableHLO module has no counterpart " * 
                    "at ps.$(join(path, '.'))"
                ))
            end
            where_ = "weight $(repr(a.name)) (ps.$(join(path, '.')))"
        end

        x isa AbstractArray || throw(ArgumentError("$where_ must be an array, got $(typeof(x))"))
        (size(x) == a.shape && eltype(x) === a.dtype) || throw(ArgumentError(
            "$where_ has $(eltype(x))$(size(x)) but the module expects $(a.dtype)$(a.shape)"
        ))
    end
    return nothing
end

"""
    CompiledHLOModule(src::StableHLOSource, inputs, ps, st, ct; kwargs...)

Compile an imported StableHLO module. As with a layer, `inputs`, `ps`, `st` and `ct` are prototypes
on the Reactant device, and every keyword of the layer form applies. `inputs` must be a NamedTuple
keyed by the source's input names. `outputs` defaults to the source's declared results, so the
discovery execution is skipped.
"""
function CompiledHLOModule(src::StableHLOSource, inputs, ps, st, ct;
    outputs::Union{Nothing,NamedTuple}=nothing, kwargs...)

    _check_source_prototypes(src, inputs, ps, ())
    
    return CompiledHLOModule(_HLOCall(src), inputs, ps, st, ct;
        outputs=isnothing(outputs) ? output_shapes(src) : outputs, kwargs...)
end

"""
    CompiledHLOStack(src::StableHLOSource, inputs, ps, st, ct; depth, chunk_size = 1, kwargs...)

Replay an exported block `depth ÷ chunk_size` times. `src` is ONE chunk: a block (`chunk_size = 1`)
or `chunk_size` blocks exported as one module. Its weights are looked up under `ps_path` (default
`(:blocks,)`): the source's weight names must already read `block_j.<name>` for `j = 1 … chunk_size`,
except when `chunk_size = 1`, where unprefixed names are placed under `ps_key(1)`. With
`shared_ps = true` (weight-tied replay) names are looked up in `ps` directly. `ps` holds the WHOLE
stack's weights (`blocks.block_1 … block_depth`), see [`load_params`](@ref); every other keyword is as
in the layer form.
"""
function CompiledHLOStack(src::StableHLOSource, inputs, ps, st, ct;
    depth::Int, chunk_size::Int=1,
    ps_path::Tuple{Vararg{Symbol}}=(:blocks,), ps_key=i -> Symbol("block_", i),
    shared_ps::Union{Bool,StaticBool}=false,
    outputs::Union{Nothing,Tuple{Vararg{Symbol}}}=nothing, kwargs...)

    shared = shared_ps isa StaticBool ? shared_ps isa True : shared_ps
    prefix = shared ? () : _stack_prefix(src, ps_path, ps_key, chunk_size)
    proto_ps = shared ? ps : _chunk_slice(ps_path, ps_key, ps, 1, chunk_size)
    _check_source_prototypes(src, inputs, proto_ps, prefix)
    
    return compiled_hlo_stack(_HLOCall(src; prefix), inputs, ps, st, ct;
        depth, chunk_size, ps_path, ps_key, shared_ps,
        outputs=isnothing(outputs) ? output_keys(src) : outputs, kwargs...
    )
end

function _stack_prefix(src::StableHLOSource, ps_path, ps_key, chunk_size)
    firsts = Set(first(split(a.name, '.')) for a in src.args if a.role === :weight)
    local_keys = Set(String(ps_key(j)) for j in 1:chunk_size)
    firsts ⊆ local_keys && return ps_path
    chunk_size == 1 && return (ps_path..., ps_key(1))
    throw(ArgumentError(
        "with chunk_size = $chunk_size the source's weight names must read " *
        "$(ps_key(1)).<name> … $(ps_key(chunk_size)).<name>; found top-level " *
        "names $(sort!(collect(setdiff(firsts, local_keys))))"
    ))
end

# They need `using PythonCall`, and `torch`, `torchax`, `jax` and `safetensors` in the Python that
# PythonCall uses (set `JULIA_PYTHONCALL_EXE`; see `python/requirements.txt`). The same exporters are a
# plain Python module, `python/stablehlo_models_export.py`, usable without Julia.

"""
    export_torch(module, example_inputs, dir; 
        input_names, output_names, gelu_tanh = true, force = false, rewrite = true
    ) -> StableHLOSource

Export a PyTorch `nn.Module` (a `Py`) with `torch.export` and torchax to a bundle in `dir`, and return
the [`StableHLOSource`](@ref) read back from it. Requires `using PythonCall`.

`example_inputs` is a tuple of torch tensors. `input_names` / `output_names` name the inputs and
results, which become the keys of the NamedTuples you pass to and get from the compiled module.
`gelu_tanh` exports `nn.GELU` in its tanh form (the exact erf form gives NaN gradients), leaving `module`
as it was, including its train/eval mode; `force`
overwrites an existing `dir`; `rewrite` applies [`rewrite_stablehlo`](@ref).
"""
function export_torch end

"""
    export_torch_stack(blocks, example_inputs, dir; chunk_size = 1, input_names, output_names,
                       gelu_tanh = true, force = false, rewrite = true) -> StableHLOSource

Export `blocks` (a Python list / `ModuleList` of identically structured modules, each mapping its
carry to a carry of the same structure) as ONE chunk of `chunk_size` blocks, plus every block's
weights as `blocks.block_i.*`. Pair the result with `load_params(src)` and
`CompiledHLOStack(src, inputs, ps, st, ct; depth = length(blocks), chunk_size)`. Name the results like
the carry inputs so a chunk's output feeds the next chunk. Requires `using PythonCall`.
"""
function export_torch_stack end

"""
    export_jax(fn, params, example_inputs, dir; 
        input_names, output_names, force = false, rewrite = true
    ) -> StableHLOSource

Export the JAX function `fn(params, *inputs)` with `jax.export`. `params` is a pytree of arrays (a
nested Python dict); its leaves become the weights, named by their dot-joined path (`fc.w`).
Requires `using PythonCall`.
"""
function export_jax end
