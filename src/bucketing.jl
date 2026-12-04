# ── shape buckets and padding ───────────────────────────────────────────────────────────────────
#
# A compiled model is specialised to its input shapes, and each NEW shape costs a full build (about
# 20 s for AlphaFold2 on CPU, of which only ~25 % is the native XLA compile; the rest is tracing) plus
# a first call that traces the host-side glue again. A user folding many differently sized targets
# pays that per size.
#
# The remedy is to compile a few BUCKETS (padded sizes) and route every input to one of them,
# padding on the way in and slicing the padding off on the way out:
#
#   dims(inputs)  ->  real sizes             (what is the input's size along each bucketed dimension?)
#   choose_bucket ->  reuse / build / new    (is an existing bucket close enough, or compile another?)
#   pad(inputs, bucket)                       (embed the input in the bucket, masks stay false there)
#   run(model, ps, st, padded)                (the model's own call)
#   unpad(outputs, real)                      (slice the padding off again)
#
# Padding is only CORRECT if the model's masks keep the padded region inert; nothing here can know
# that, so [`check_padding_invariance`](@ref) compares a padded run to an exact-size one.
#
# How to pad is supplied in one of three ways, an explicit argument winning over a registered default:
# user functions (`pad`, `unpad`, `dims`), a declarative [`PadSpec`](@ref), or the spec an architecture
# registered with [`pad_spec`](@ref).

# ── PadSpec ─────────────────────────────────────────────────────────────────────────────────────

"""
    PadSpec(; inputs, outputs = (;), fill = (;))

Declarative description of how to pad a model's inputs and slice its outputs.

`inputs` maps an input key to the axes that carry a named dimension:

    PadSpec(inputs  = (seq_mask = (N = 1,), pair = (N = (1, 2),), msa = (N = 2,)),
            outputs = (positions = (N = 1,),),
            fill    = (aatype = 20,))

means a bucket `(N = 64,)` pads `seq_mask` along axis 1, `pair` along axes 1 and 2 and `msa` along axis 2
out to 64, and `positions` is sliced back to the real `N` along axis 1. Several dimensions may be named
(`(N = 1, M = 2)`), and they need not all be present in every key. An axis is an `Int` or a tuple of them.

Padded entries are `zero(eltype)` (so `false` for a mask) unless `fill` gives the key another value. Keys
that are not mentioned pass through unchanged, so shape-independent inputs need no entry.

Padding is performed on the host: `inputs` are host arrays (as a featuriser returns them) and the padded
arrays are host arrays too, to be moved to the device by the model's own call. Outputs that need no
slicing stay on the device; a sliced output is returned as a host `Array`.
"""
struct PadSpec{I<:NamedTuple,O<:NamedTuple,F<:NamedTuple}
    inputs::I
    outputs::O
    fill::F
end

PadSpec(; inputs, outputs=(;), fill=(;)) = PadSpec(NamedTuple(inputs), NamedTuple(outputs), NamedTuple(fill))

_axes(a::Integer) = (Int(a),)
_axes(a) = Tuple(Int(x) for x in a)

"""
    real_dims(spec::PadSpec, inputs::NamedTuple) -> NamedTuple

The size of every dimension `spec` names, read from `inputs`. Throws when two keys disagree about a
dimension's size, or a declared key or axis is missing.
"""
function real_dims(spec::PadSpec, inputs::NamedTuple)
    names = Symbol[]
    sizes = Dict{Symbol,Int}()
    where_ = Dict{Symbol,String}()
    for (key, dimaxes) in pairs(spec.inputs)
        haskey(inputs, key) || throw(ArgumentError(
            "PadSpec names input $(repr(key)), but the inputs only have $(keys(inputs))"))
        a = getproperty(inputs, key)
        for (dim, axes) in pairs(dimaxes), ax in _axes(axes)
            ax <= ndims(a) || throw(ArgumentError(
                "PadSpec puts dimension $(repr(dim)) on axis $ax of $(repr(key)), which has $(ndims(a)) axes"))
            n = size(a, ax)
            if haskey(sizes, dim)
                sizes[dim] == n || throw(ArgumentError(
                    "dimension $(repr(dim)) is $(sizes[dim]) along $(where_[dim]) but $n along " *
                    "axis $ax of $(repr(key))"))
            else
                push!(names, dim)
                sizes[dim] = n
                where_[dim] = "axis $ax of $(repr(key))"
            end
        end
    end
    return NamedTuple{Tuple(names)}(Tuple(sizes[d] for d in names))
end

"""
    pad_inputs(spec::PadSpec, inputs::NamedTuple, bucket::NamedTuple) -> NamedTuple

`inputs` with every array `spec` names padded out to `bucket`. A bucket smaller than the input along some
dimension is an error, never a silent truncation.
"""
function pad_inputs(spec::PadSpec, inputs::NamedTuple, bucket::NamedTuple)
    out = inputs
    for (key, dimaxes) in pairs(spec.inputs)
        a = getproperty(inputs, key)
        target = collect(size(a))
        for (dim, axes) in pairs(dimaxes), ax in _axes(axes)
            haskey(bucket, dim) || throw(ArgumentError("bucket $bucket has no dimension $(repr(dim))"))
            b = getproperty(bucket, dim)
            b >= size(a, ax) || throw(ArgumentError(
                "bucket $(dim) = $b is smaller than the input's $(size(a, ax)) along axis $ax of $(repr(key))"))
            target[ax] = b
        end
        Tuple(target) == size(a) && continue
        src = a isa Array ? a : Array(a)
        v = haskey(spec.fill, key) ? getproperty(spec.fill, key) : zero(eltype(src))
        p = fill(convert(eltype(src), v), target...)
        p[(1:s for s in size(src))...] = src
        out = merge(out, NamedTuple{(key,)}((p,)))
    end
    return out
end

"""
    unpad_outputs(spec::PadSpec, outputs::NamedTuple, real::NamedTuple) -> NamedTuple

`outputs` with every array `spec.outputs` names sliced back to the real sizes in `real`.
"""
function unpad_outputs(spec::PadSpec, outputs::NamedTuple, real::NamedTuple)
    out = outputs
    for (key, dimaxes) in pairs(spec.outputs)
        haskey(outputs, key) || continue
        a = getproperty(outputs, key)
        idx = Any[Colon() for _ in 1:ndims(a)]
        changed = false
        for (dim, axes) in pairs(dimaxes), ax in _axes(axes)
            n = getproperty(real, dim)
            size(a, ax) == n && continue
            idx[ax] = 1:n
            changed = true
        end
        changed || continue
        host = a isa Array ? a : Array(a)
        out = merge(out, NamedTuple{(key,)}((host[idx...],)))
    end
    return out
end

"""
    pad_spec(name) -> Union{Nothing,PadSpec}

The padding an architecture registered for itself, keyed on its name tag (`static(:my_model)`, the first
type parameter of its [`CompiledHLOModel`](@ref)). `nothing` when there is none. A model package adds a
method in its extension:

    StableHLOModels.pad_spec(::StaticSymbol{:alphafold2}) = PadSpec(inputs = (...), outputs = (...))
"""
pad_spec(::Any) = nothing
pad_spec(name::Symbol) = pad_spec(static(name))

# ── the ladder ──────────────────────────────────────────────────────────────────────────────────

"""
    ShapeLadder(; step = 32, growth = 1.0, max_waste = 4.0, cost_exponent = 2.0)

Which bucket sizes exist, and how much padding is acceptable before a new bucket is worth compiling.

Sizes start at `step` and rise in multiples of it (`step` may be a `NamedTuple` giving one step per
dimension). `growth > 1` makes the ladder geometric instead: each rung is at least `growth` times the one
below, rounded up to a multiple of `step`, so far fewer buckets cover a wide range of sizes.

Running an input of real size `n` in a bucket of size `b` costs roughly `(b / n)^cost_exponent` times what
an exact build would (the product over all dimensions); the exponent is 2 for a pair-representation model
whose cost grows with the square of the length. A bucket is reused only while that waste is at most
`max_waste`; otherwise a new bucket at the next rung above the input is compiled.
"""
struct ShapeLadder{S}
    step::S
    growth::Float64
    max_waste::Float64
    cost_exponent::Float64
end

function ShapeLadder(; step=32, growth::Real=1.0, max_waste::Real=4.0, cost_exponent::Real=2.0)
    growth >= 1 || throw(ArgumentError("growth must be ≥ 1, got $growth"))
    max_waste >= 1 || throw(ArgumentError("max_waste must be ≥ 1, got $max_waste"))
    return ShapeLadder{typeof(step)}(step, Float64(growth), Float64(max_waste), Float64(cost_exponent))
end

function _step(l::ShapeLadder, dim::Symbol)
    s = l.step isa NamedTuple ? getproperty(l.step, dim) : l.step
    s >= 1 || throw(ArgumentError("ladder step for $(repr(dim)) must be ≥ 1, got $s"))
    return Int(s)
end

"""
    bucket_for(ladder::ShapeLadder, real::NamedTuple) -> NamedTuple

The smallest rung of `ladder`, in every dimension, that holds `real`.
"""
function bucket_for(l::ShapeLadder, real::NamedTuple)
    return map(keys(real)) do dim
        n = getproperty(real, dim)
        s = _step(l, dim)
        rung = s
        while rung < n
            nxt = rung + s
            l.growth > 1 && (nxt = max(nxt, s * ceil(Int, rung * l.growth / s)))
            rung = nxt
        end
        dim => rung
    end |> NamedTuple
end

_fits(bucket::NamedTuple, real::NamedTuple) =
    all(d -> haskey(bucket, d) && getproperty(bucket, d) >= getproperty(real, d), keys(real))

# Relative cost of running `real` in `bucket`: ≥ 1, and 1 for an exact fit.
_waste(l::ShapeLadder, bucket::NamedTuple, real::NamedTuple) =
    prod(getproperty(bucket, d) / getproperty(real, d) for d in keys(real))^l.cost_exponent

"""
    choose_bucket(ladder, built, declared, real) -> (action, bucket)

Decide where an input of size `real` runs. `built` are buckets already compiled, `declared` buckets known
(for instance loaded from disk) but not compiled yet. A pure function.

  * `(:reuse, b)`: a built bucket holds `real` within `ladder.max_waste`; the least wasteful one.
  * `(:build, b)`: only a declared bucket does; compile it.
  * `(:new, b)`: neither does; compile the next rung of the ladder above `real`.
"""
function choose_bucket(l::ShapeLadder, built, declared, real::NamedTuple)
    best(cands) = begin
        ok = [b for b in cands if _fits(b, real) && _waste(l, b, real) <= l.max_waste]
        isempty(ok) ? nothing : argmin(b -> (_waste(l, b, real), prod(values(b))), ok)
    end
    b = best(built)
    b === nothing || return (:reuse, b)
    b = best(declared)
    b === nothing || return (:build, b)
    target = bucket_for(l, real)
    target in built && return (:reuse, target)
    target in declared && return (:build, target)
    return (:new, target)
end

# ── BucketedModel ───────────────────────────────────────────────────────────────────────────────

# `run` may be handed the usual `predict` result `(outputs, st)`; only the outputs matter here.
_outputs_of(x::Tuple{NamedTuple,Any}) = first(x)
_outputs_of(x::NamedTuple) = x
_outputs_of(x) = x

# The generic call of a model, and a standalone module: Lux-style, on freshly moved inputs.
_default_run(dev) = (model, ps, st, inputs) -> model(dev(inputs), ps, st)

_prepare(m::CompiledHLOModel, ps, st, dev) = prepare_params(m, ps, st; dev)
_prepare(m, ps, st, dev) = (dev(ps), dev(st))

"""
    BucketedModel(builder, ps, st; name, spec, pad, unpad, dims, run, ladder, buckets, template, dev)

A model compiled for a few padded sizes. Call it with an input `NamedTuple`:

    bm = BucketedModel(build, ps, st; name = :my_model, run = my_predict)
    outputs = bm(inputs; num_recycles = 3)

An input is padded to a suitable bucket (see [`ShapeLadder`](@ref)), run in it, and the outputs sliced back
to the real size. A bucket is compiled the first time it is needed and reused after that.

# Arguments
- `builder(padded_inputs, bucket) -> model`: compile the model for inputs shaped like `padded_inputs`
  (`bucket` is the size it was padded to). Called once per bucket.
- `ps`, `st`: the model's host parameters and state. They are moved to the device ONCE, by
  [`prepare_params`](@ref) of the first compiled model, and shared by every bucket, so they must not depend
  on the bucket size.

!!! note "`st` is not threaded between calls"
    Every call starts from the same prepared `st`; the state `run` returns is dropped, since it may be shaped
    for that bucket or belong to that input. A model that draws from an rng in `st` therefore repeats its
    sample on the same input. A `run` that needs fresh randomness has to supply it itself.

# How to pad (resolved in this order; an explicit argument always wins)
1. `pad(inputs, bucket) -> padded`, `unpad(outputs, real) -> outputs`, `dims(inputs) -> real::NamedTuple`:
   your own functions, each independently optional.
2. `spec::PadSpec`.
3. Neither given: the spec registered with [`pad_spec`](@ref) for `name`.
Throws if some function cannot be resolved. Anonymous functions work in a session; to save a bucketed model
(see `save_bucketed`) they must be named, top-level functions.

# Keywords
- `run(model, ps, st, padded_inputs; kwargs...)`: the model's own call, given the prepared parameters and
  host `padded_inputs` (moving them to the device is its job). May return `outputs` or `(outputs, st)`.
  Default: the Lux-style call `model(dev(inputs), ps, st)` with the `dev` below; it takes no keywords.
- `ladder`: a [`ShapeLadder`](@ref).
- `buckets`: buckets to declare up front (they are compiled on first use, or with [`warm!`](@ref)).
- `template`: example inputs of any size, used by `warm!` to build a bucket before real inputs arrive.
  Defaults to the first inputs seen.
- `dev`: the device parameters are moved to (default `Lux.reactant_device()`).
"""
mutable struct BucketedModel
    builder::Any
    run::Any
    padfn::Any
    unpadfn::Any
    dimsfn::Any
    ladder::ShapeLadder
    ps::Any
    st::Any
    dev::Any
    prepared::Any
    built::Dict{Any,Any}
    seconds::Dict{Any,Float64}     # bucket => seconds its build took
    declared::Vector{Any}
    template::Any
    name::Any
    lock::ReentrantLock
end

function BucketedModel(builder, ps, st; name=nothing, spec::Union{Nothing,PadSpec}=nothing,
    pad=nothing, unpad=nothing, dims=nothing, run=nothing, ladder::ShapeLadder=ShapeLadder(),
    buckets=(), template=nothing, dev=Lux.reactant_device())

    if spec === nothing && (pad === nothing || unpad === nothing || dims === nothing) && name !== nothing
        spec = pad_spec(name)
    end
    missing_ = String[]
    spec === nothing && dims === nothing && push!(missing_, "`dims`")
    spec === nothing && pad === nothing && push!(missing_, "`pad`")
    spec === nothing && unpad === nothing && push!(missing_, "`unpad`")
    isempty(missing_) || throw(ArgumentError(
        "no way to pad: $(join(missing_, ", ")) not given, and " *
        (name === nothing ? "no `name` was passed to look up a registered `pad_spec`" :
         "no `pad_spec` is registered for $(repr(name))") *
        ". Pass your own `pad`/`unpad`/`dims` functions, or a `spec = PadSpec(...)`."))
    dimsfn = dims !== nothing ? dims : (x -> real_dims(spec, x))
    padfn = pad !== nothing ? pad : ((x, b) -> pad_inputs(spec, x, b))
    unpadfn = unpad !== nothing ? unpad : ((o, r) -> unpad_outputs(spec, o, r))
    runfn = run !== nothing ? run : _default_run(dev)
    bm = BucketedModel(builder, runfn, padfn, unpadfn, dimsfn, ladder, ps, st, dev, nothing,
        Dict{Any,Any}(), Dict{Any,Float64}(), Any[], template, name, ReentrantLock())
    declare_buckets!(bm, buckets...)
    return bm
end

_nt(b::NamedTuple) = b
_nt(b) = throw(ArgumentError("a bucket is a NamedTuple of dimension sizes, e.g. (N = 64,); got $(repr(b))"))

"""
    declare_buckets!(bm, buckets...) -> bm

Make `buckets` known to `bm` without compiling them. An input that fits one of them closely enough is run
in it (compiling it then) in preference to inventing a new size.
"""
function declare_buckets!(bm::BucketedModel, buckets...)
    lock(bm.lock) do
        for b in buckets
            b = _nt(b)
            b in bm.declared || b in keys(bm.built) || push!(bm.declared, b)
        end
    end
    return bm
end

"""
    built_buckets(bm) -> Vector{NamedTuple}
    declared_buckets(bm) -> Vector{NamedTuple}

The buckets compiled so far, and those known but not yet compiled.
"""
built_buckets(bm::BucketedModel) = lock(() -> collect(NamedTuple, keys(bm.built)), bm.lock)
declared_buckets(bm::BucketedModel) = lock(() -> collect(NamedTuple, bm.declared), bm.lock)

# Compile `bucket` if it has not been, from `padded` (already padded to it). Holds the lock throughout:
# two threads asking for the same bucket must not both pay for it.
function _model_for!(bm::BucketedModel, bucket::NamedTuple, padded)
    return lock(bm.lock) do
        get!(bm.built, bucket) do
            t0 = time()
            model = bm.builder(padded, bucket)
            bm.seconds[bucket] = time() - t0
            bm.prepared === nothing && (bm.prepared = _prepare(model, bm.ps, bm.st, bm.dev))
            filter!(!=(bucket), bm.declared)
            model
        end
    end
end

function _run_in!(bm::BucketedModel, inputs::NamedTuple, bucket::NamedTuple; kwargs...)
    padded = bm.padfn(inputs, bucket)
    model = _model_for!(bm, bucket, padded)
    ps, st = bm.prepared
    return _outputs_of(bm.run(model, ps, st, padded; kwargs...))
end

"""
    (bm::BucketedModel)(inputs::NamedTuple; bucket = nothing, kwargs...) -> outputs

Run `inputs` through the best bucket (or `bucket`, when given: its sizes must hold the input) and return
the unpadded outputs. Other keywords go to the model's `run`.
"""
function (bm::BucketedModel)(inputs::NamedTuple; bucket=nothing, kwargs...)
    real = bm.dimsfn(inputs)
    bm.template === nothing && (bm.template = inputs)
    b = if bucket === nothing
        lock(bm.lock) do
            last(choose_bucket(bm.ladder, collect(NamedTuple, keys(bm.built)), bm.declared, real))
        end
    else
        _nt(bucket)
    end
    return bm.unpadfn(_run_in!(bm, inputs, b; kwargs...), real)
end

"""
    warm!(bm, buckets...) -> bm

Compile `buckets` now rather than on first use, from the `template` inputs (given at construction, or the
first inputs `bm` was called with).
"""
function warm!(bm::BucketedModel, buckets...)
    bm.template === nothing && throw(ArgumentError(
        "warm! needs example inputs to pad: pass `template = ...` when constructing the BucketedModel, " *
        "or call it once first"))
    for b in buckets
        b = _nt(b)
        _model_for!(bm, b, bm.padfn(bm.template, b))
    end
    return bm
end

"""
    check_padding_invariance(bm, inputs; bucket = nothing, rtol = 1e-4, atol = 1e-5, kwargs...)

The correctness gate for padding: run `inputs` exactly (a bucket of the real size, which compiles an
exact-size model) and padded into `bucket` (default: the next ladder rung strictly above the input in every
dimension, so there is always padding to test), and compare the unpadded
outputs. Padding is only valid when the model's masks keep the padded region inert; this is how to find out.

Arrays and numbers are compared, also inside nested `NamedTuple`s, tuples and arrays of arrays.

Returns `(; ok, bucket, maxabs, mismatched)`: `maxabs` the largest absolute difference per output key,
`mismatched` the keys beyond tolerance (or whose shapes or structure differ). `ok` is `false` when nothing
could be compared. `kwargs` go to the model's `run`.
"""
function check_padding_invariance(bm::BucketedModel, inputs::NamedTuple; bucket=nothing,
    rtol::Real=1.0e-4, atol::Real=1.0e-5, kwargs...)

    real = bm.dimsfn(inputs)
    b = bucket === nothing ? bucket_for(bm.ladder, map(n -> n + 1, real)) : _nt(bucket)
    exact = bm(inputs; bucket=real, kwargs...)
    padded = bm(inputs; bucket=b, kwargs...)
    maxabs = Pair{Symbol,Float64}[]
    bad = Symbol[]
    compared = 0
    for k in keys(exact)
        haskey(padded, k) || (push!(bad, k); continue)
        n, same, d = _compare_outputs(getproperty(exact, k), getproperty(padded, k); rtol, atol)
        compared += n
        n > 0 && push!(maxabs, k => d)
        same || push!(bad, k)
    end
    return (; ok=compared > 0 && isempty(bad), bucket=b, maxabs=NamedTuple(maxabs), mismatched=Tuple(bad))
end

_host_value(x::AbstractArray) = Array(x)
_host_value(x::Reactant.AbstractConcreteNumber) = Reactant.to_number(x)
_host_value(x) = x

# `(n, same, maxabs)` for one output: how many numeric leaves were compared, whether all of them agree,
# and their largest absolute difference. Anything that is neither numeric nor a container is passed over.
function _compare_outputs(x, y; rtol, atol)
    if x isa Union{NamedTuple,Tuple} || (x isa AbstractArray && !(eltype(x) <: Number))
        (y isa Union{NamedTuple,Tuple,AbstractArray} && keys(x) == keys(y)) || return (1, false, Inf)
        n, same, d = 0, true, 0.0
        for k in keys(x)
            nk, samek, dk = _compare_outputs(x[k], y[k]; rtol, atol)
            n, same, d = n + nk, same & samek, max(d, dk)
        end
        return (n, same, d)
    end
    x isa Union{Number,AbstractArray} || return (0, true, 0.0)
    y isa Union{Number,AbstractArray} || return (1, false, Inf)
    a, b = _host_value(x), _host_value(y)
    size(a) == size(b) || return (1, false, Inf)
    return (1, isapprox(a, b; rtol, atol), Float64(maximum(abs, a .- b; init=0.0)))
end

function Base.show(io::IO, bm::BucketedModel)
    print(io, "BucketedModel(", length(bm.built), " built, ", length(bm.declared), " declared bucket(s)")
    isempty(bm.built) || print(io, ": ", join(string.(collect(keys(bm.built))), ", "))
    print(io, ")")
end
