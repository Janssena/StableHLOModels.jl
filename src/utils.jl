# ── NamedTuple plumbing ─────────────────────────────────────────────────────────────────────────

# Walk a path of field names into a nested NamedTuple: `_getpath(ps, (:blocks,))` → `ps.blocks`.
_getpath(x, ::Tuple{}) = x
_getpath(x, p::Tuple) = _getpath(getproperty(x, first(p)), Base.tail(p))

# Inverse of `_getpath`: wrap `v` so that `_getpath(_nest(p, v), p) === v`.
_nest(::Tuple{}, v) = v
_nest(p::Tuple, v) = NamedTuple{(first(p),)}((_nest(Base.tail(p), v),))

# Replace the value at `path` inside `x`, keeping every other field. Used to scatter a chunk's
# updated state back into the whole stack's state.
_setpath(_, ::Tuple{}, v) = v
function _setpath(x::NamedTuple{K}, p::Tuple{Symbol,Vararg{Symbol}}, v) where {K}
    h = first(p)
    return NamedTuple{K}(map(k -> k === h ? _setpath(getfield(x, k), Base.tail(p), v) :
                                  getfield(x, k), K))
end

# Keys of `nt` that a gradient CAN flow through. Bool masks, integer index tensors and anything
# non-array are excluded — Enzyme cannot differentiate them, and the alternative to inferring this
# is making every caller declare it. Note this is only the *upper bound*: whether a gradient
# SHOULD flow is a modelling choice the caller makes with `active`, because nothing about a tensor
# says it is meant to be held fixed.
_differentiable(nt::NamedTuple{K}) where {K} =
    Tuple(k for k in K if getproperty(nt, k) isa AbstractArray &&
                          eltype(getproperty(nt, k)) <: AbstractFloat)

function _resolve_active(inputs::NamedTuple, active)
    can = _differentiable(inputs)
    active === nothing && return can
    for k in active
        k in keys(inputs) || throw(ArgumentError("active key $(repr(k)) is not an input"))
        k in can || throw(ArgumentError(
            "active key $(repr(k)) is a $(typeof(getproperty(inputs, k))); only float-valued " *
            "arrays can carry a gradient"))
    end
    # Preserve `inputs` order rather than the caller's, so the traced signature is a function of
    # the model, not of how the keyword happened to be written.
    return Tuple(k for k in keys(inputs) if k in active)
end

_split(nt::NamedTuple, dk::Tuple) =
    (NamedTuple{dk}(nt), NamedTuple{Tuple(k for k in keys(nt) if !(k in dk))}(nt))

# ⟨out, ct⟩ over the seeded output keys. `ntuple(…, Val(N))` unrolls, so `K[i]` is a literal in each
# body and the whole fold stays inferable — which matters because this runs inside the trace.
function _seed(out, ct::NamedTuple{K}) where {K}
    return sum(ntuple(i -> sum(getproperty(out, K[i]) .* getproperty(ct, K[i])), Val(length(K))))
end

_accumulate(::Nothing, new) = new
_accumulate(acc, new) = acc .+ new

# ── state reconciliation ────────────────────────────────────────────────────────────────────────

"""
    _reconcile_state(st_in, st_out)

Coerce a returned state back to the layout of the state that was passed *in*.

A compiled thunk's `st` argument has its type baked in, but a Lux layer's returned state is not
always structurally identical to what it was handed: nested sub-states drop empty entries
(`swish_gate` loses `:gate`) or reorder them (`adaln`), and the thunk then rejects the returned
state on type grounds. Keeping the input's key structure and taking the output's *value* wherever
the key exists fixes this generally, without touching each layer's plumbing.

Verified on a layer reproducing that exact asymmetry: threading the raw returned state fails,
threading the reconciled one succeeds with the rng correctly advanced.
"""
_reconcile_state(a::NamedTuple{K}, b::NamedTuple) where {K} =
    NamedTuple{K}(map(k -> haskey(b, k) ? _reconcile_state(getfield(a, k), getfield(b, k)) :
                           getfield(a, k), K))
_reconcile_state(_, b) = b

# ── rng protection ──────────────────────────────────────────────────────────────────────────────

"""
    _protect_rngs(st)

Replicate every rng reachable in `st`, so running a thunk cannot disturb the caller's state.

XLA may **donate** an input buffer. A layer that draws straight from `st.rng` instead of a
`Lux.replicate` of it therefore does not merely advance the caller's rng in place — it can leave the
caller's buffer deleted, and reading it afterwards fails with "Buffer has been deleted or donated".
Two calls with the same `st` then disagree, which looks like a seeding bug and is an aliasing one.

Replicating on the way in makes `forward`/`backward` total with respect to the state they are
handed: the input is never modified, and the *returned* state carries the advanced rng. The cost is
a copy of a 2-element `UInt64` device buffer per rng.
"""
_protect_rngs(x::AbstractRNG) = Lux.replicate(x)
_protect_rngs(nt::NamedTuple{K}) where {K} =
    NamedTuple{K}(map(k -> _protect_rngs(getfield(nt, k)), K))
_protect_rngs(t::Tuple) = map(_protect_rngs, t)
_protect_rngs(x) = x

# ── array construction ──────────────────────────────────────────────────────────────────────────

# A zero array of the given shape, on whatever device `x` lives on — which is what lets an
# architecture's glue build a recycling carry's initial value without knowing which side of the
# boundary it is on.
#
# Host arrays take the obvious route. `similar` inherits the array TYPE, so this produces an
# `Array` from a host prototype.
_zeros_like(x::AbstractArray, dims::Integer...) = fill!(similar(x, dims...), zero(eltype(x)))

# Reactant DEVICE arrays build on the host and transfer instead.
#
# `similar` on a device array is an eager allocation through the PJRT client, and not every plugin
# implements it: the jax-mps Metal plugin SEGFAULTS on it — on `similar` alone, before any `fill!`
# — which takes the process with it rather than raising. Allocating host-side and moving uses only
# the host->device transfer every plugin supports. At the sizes this is called for (a recycling
# carry, not an activation) the copy is noise, and it happens once per prediction.
#
# `client`/`device` come from `x` rather than from the process default backend: an assembly may
# hold arrays on a client that is not the default, and a zeros buffer on the wrong client surfaces
# as a crash at the next thunk call rather than as an error here.
_zeros_like(x::Reactant.ConcretePJRTArray, dims::Integer...) =
    Reactant.ConcretePJRTArray(zeros(eltype(x), dims...);
        client=Reactant.XLA.client(x), device=Reactant.XLA.device(x))

_zeros_like(x::Reactant.ConcreteIFRTArray, dims::Integer...) =
    Reactant.ConcreteIFRTArray(zeros(eltype(x), dims...);
        client=Reactant.XLA.client(x), device=Reactant.XLA.device(x))

# ── crossing back from a compiled thunk ─────────────────────────────────────────────────────────

"""
    _concrete(x)

Collapse a lazy `Base.ReshapedArray` returned by a compiled thunk into a real device array.

Reactant does not fold `reshape` back into a concrete array: **any** `reshape` inside a traced
function comes back as a `Base.ReshapedArray` wrapping a `ConcretePJRTArray` (verified — a
broadcast with no reshape returns a clean array, `Lux.Dense` on an N-D input returns a 3-D
`ReshapedArray` over a 2-D parent, because `Dense` reshapes to a matrix internally and back).

That matters because a thunk's argument types are baked at trace time: feeding a `ReshapedArray`
to a thunk traced on a plain array is a `MisMatchedThunkTypeError`, so chaining two compiled
entries fails unless the wrapper is dropped in between.

It is done HERE, once, at the boundary where thunk outputs cross back — not in each architecture's
entries. The hazard belongs to the compiled boundary, not to any model: it is triggered by a
reshape in *anyone's* code, `Lux.Dense`'s included, and it cannot arise natively at all, since
`reshape` of an `Array` takes Julia's fast path and returns an `Array`.
"""
_concrete(x::Base.ReshapedArray) = copy(x)
_concrete(nt::NamedTuple) = map(_concrete, nt)
_concrete(t::Tuple) = map(_concrete, t)
_concrete(x) = x

# ── array I/O at the boundary ───────────────────────────────────────────────────────────────────

"""
    _KeyAdapter{IN,OUT}(layer)

Adapts a layer that speaks plain arrays to the NamedTuple protocol a compiled entry uses.

`IN` names the input field to hand the layer as a bare array (`nothing` passes the whole
NamedTuple); `OUT` names the layer's bare-array return (`nothing` means it already returns a
NamedTuple). Both are type parameters, so the mapping is a compile-time constant and costs nothing
in the traced program — it is field access on a NamedTuple whose keys are known at trace time.

This is the ONE adapter in the system, applied by the constructors when `in_key`/`out_key` are
given. It exists so that an architecture never has to define its own: passing a model's real layer
plus two keywords is the whole interface. When neither key is set the layer is used unwrapped, so
the common case carries no wrapper at all — and keeps its own name in diagnostics.
"""
struct _KeyAdapter{IN,OUT,L}
    layer::L
end

_KeyAdapter(layer, in_key, out_key) = _KeyAdapter{in_key,out_key,typeof(layer)}(layer)

# `layer` unwrapped when nothing needs adapting: fewer frames, and a real name in error messages.
_adapt(layer, ::Nothing, ::Nothing) = layer
_adapt(layer, in_key, out_key) = _KeyAdapter(layer, in_key, out_key)

_call(::Nothing, l, inputs, ps, st) = l(inputs, ps, st)
_call(IN::Symbol, l, inputs, ps, st) = l(getproperty(inputs, IN), ps, st)

_name(::Nothing, y) = y
_name(OUT::Symbol, y) = NamedTuple{(OUT,)}((y,))

function (a::_KeyAdapter{IN,OUT})(inputs::NamedTuple, ps, st) where {IN,OUT}
    y, stn = _call(IN, a.layer, inputs, ps, st)
    return _name(OUT, y), stn
end

# The name to blame in an error: the wrapped layer's, never the adapter's.
_layer_name(a::_KeyAdapter) = _layer_name(a.layer)
_layer_name(l) = nameof(typeof(l))

# ── plain-array I/O ─────────────────────────────────────────────────────────────────────────────

"""
    _ARRAY_KEY

The field name a bare array is carried under internally.

Array I/O is a *façade*: an array argument is wrapped into a one-field NamedTuple on the way in and
unwrapped on the way out, so there is exactly ONE compiled path rather than an array path and a
NamedTuple path that could drift apart. The sentinel doubles as the marker — a module is in array
mode exactly when its active/output keys are `(_ARRAY_KEY,)` — which keeps the mode off the type
parameters entirely.

Leading underscore so it cannot collide with a real feature name.
"""
const _ARRAY_KEY = :_array

_wrap_io(x::AbstractArray) = NamedTuple{(_ARRAY_KEY,)}((x,))
_wrap_io(nt::NamedTuple) = nt

_array_keyed(keys::Tuple) = keys === (_ARRAY_KEY,)

# Unwrap only when the module was BUILT for arrays, never merely because one field came back.
_unwrap_io(keys::Tuple, nt::NamedTuple) =
    _array_keyed(keys) ? getproperty(nt, _ARRAY_KEY) : nt
_unwrap_io(_, x) = x

# ── protecting a caller's buffers from donation ─────────────────────────────────────────────────

"""
    _undonated(x)

A copy of every array in `x`, so a compiled call cannot consume the caller's buffers.

XLA may **donate** an input buffer to a compiled program: rather than allocate an output, it writes
into the input's memory, and the input's contents are undefined afterwards. Reactant asks for this
by default (`donated_args = :auto`), and it is a large part of why compiled execution fits in
memory at all — a pair representation is hundreds of MB, and this package exists because reverse
mode is memory-bound. So it is wanted, not a misfeature.

What is NOT wanted is a CONSTRUCTOR spending its caller's arguments. `CompiledHLOModule` runs the
compiled forward once to discover output shapes; without this, that probe donates, and the caller's
very next `forward` on the same `inputs` reads dead memory — silently, since a donated buffer holds
plausible garbage rather than raising.

Measured, on AlphaFold2's structure module: exactly one input (`r7_0`) is clobbered per call, while
`ps` (all 45 leaves), `ct` and the remaining inputs are untouched. An argument is at risk only when
Reactant marks it donated — the traced function does not return it verbatim — AND XLA finds an
output of matching buffer size to alias into. That is narrow, but a caller cannot predict which
argument it will be, so the probe copies all of them.

The round trip through the host is what makes the copy a NEW buffer; `dev` on an array already on
the device hands back the same one (the same reason `AlphaFold2`'s `r7_0` is rebuilt that way).
Paid once per entry at BUILD time, against a compile measured in minutes.
"""
_undonated(x::AbstractArray) = copy(x)
_undonated(nt::NamedTuple) = map(_undonated, nt)
_undonated(t::Tuple) = map(_undonated, t)
_undonated(x) = x

