"""
    AbstractHLOModule

Supertype for everything this package can run. The contract, in full:

  * `forward(m, inputs, ps, st) -> (outputs::NamedTuple, st_updated)` — Lux-style. `outputs`
    carries only the fields the module *produced*; the caller merges them into its own carry.
  * `backward(m, inputs, ps, st, ct) -> (; dinputs, dps)` — the VJP of `⟨forward(inputs), ct⟩`.
  * `active_keys(m)` — input keys a gradient flows through, fixed at construction.
  * `output_keys(m)` — keys `forward` produces, recorded at construction.
  * `ct_keys(m)` — output keys the compiled VJP seeds. Baked into the traced program, so a caller
    must supply exactly these, every time; [`ct_zeros`](@ref) provides the fill for any that a
    downstream module had nothing to say about.

`(m::AbstractHLOModule)(inputs, ps, st)` is `forward`: the Lux-style call, so a compiled module is used like the layer
it was compiled from. What a whole model does ABOVE a call (host loops over entries, sampling, keyword options) is a
`predict` method of the package that owns the model, dispatched on its `CompiledHLOModel{StaticSymbol{:name}}`;
`forward` stays the name for running ONE compiled program.
"""
abstract type AbstractHLOModule end

"""
    forward(m::AbstractHLOModule, inputs::NamedTuple, ps, st) -> (outputs, st_updated)

!!! warning "`inputs` may be consumed"
    A compiled call may **donate** its input buffers — XLA writes an output into an input's memory
    instead of allocating, and that input's contents are undefined afterwards. Reactant asks for
    this by default, and it is wanted: it is a large part of why a deep model fits in memory at all.

    The consequence is that `inputs` is not guaranteed to survive the call. **Build a fresh
    `inputs` for every call**, as a model package's glue does — a recycling loop already rebuilds
    its carry each iteration, which is why the pattern usually holds without anyone noticing.

    Not every argument is at risk. Measured on one real layer (a structure module with 45 parameter leaves), exactly one input is
    clobbered per call while `ps`, `ct` and the other inputs are untouched: an
    argument is only exposed when Reactant marks it donated (the traced program does not return it
    verbatim) AND XLA finds an output of matching buffer size to alias into. A caller cannot
    predict which one that will be, so the rule is per-call freshness, not per-argument care.

    A donated buffer holds plausible garbage rather than raising, so the failure is SILENT. To opt
    out entirely, build with
    `compile_options = Reactant.CompileOptions(donated_args = :none)`, at the cost of the memory
    donation buys.
"""
function forward end

"""
    backward(m::AbstractHLOModule, inputs::NamedTuple, ps, st, ct::NamedTuple) -> (; dinputs, dps)

!!! warning "`inputs` may be consumed, and a preceding `forward` may already have consumed it"
    A VJP needs the primal point — there is no differentiating at `x` without `x` — so this re-reads
    the very `inputs` a `forward` was given, and donates them in turn (see [`forward`](@ref)).

    So `forward` followed by `backward` **on the same buffers** computes the gradient at a CORRUPTED
    point: not a crash, not a `NaN`, but the derivative of the right function at the wrong input.
    Hand `backward` a freshly built `inputs`, exactly as `forward` requires.
"""
function backward end

"""
    value_and_gradient(model, inputs, ps, st, loss::Function; kwargs...) -> (; value, outputs, dbatch, dps)
    value_and_gradient(model, inputs, ps, st, cotangent::NamedTuple; kwargs...) -> (; outputs, dbatch, dps)

A model's outputs AND its VJP, from ONE forward pass.

`loss` is a scalar function of the model's `outputs` (a `NamedTuple`, as `forward` returns them). It is
called after the forward and before the reverse walk, differentiated on the host
([`loss_cotangent`](@ref)), and its cotangent seeds the compiled backward — so a loss costs one forward,
not a `forward` to build a seed followed by the forward `value_and_gradient` runs itself. The result also
carries the loss `value`. `cotangent` is the seed itself: a NamedTuple of output cotangents over
[`ct_keys`](@ref), device arrays of the compiled element type. Whether an architecture accepts the
`loss` form is architecture-specific; the `cotangent` form is always accepted.

Implemented per architecture, dispatching on the model's name tag
(`CompiledHLOModel{StaticSymbol{:my_model}}`, …), because what has to be cached between the
forward and the reverse walk is specific to how that architecture's entries are wired. It takes the
same runtime keywords as that architecture's `predict`, and must be given the same values — a
gradient is only the gradient of the forward that was actually run.

!!! note "What one forward does and does not buy"
    It removes the duplicate glue-level forward. It cannot remove the forward sweep Enzyme runs
    inside each entry's VJP thunk: a compiled thunk is opaque to its neighbours, so an entry's
    reverse pass recomputes its own intermediates rather than reading them off a tape. The floor for
    value+gradient is one forward plus one (forward-sweep + reverse-sweep) per entry on the gradient
    path — the standard checkpointing trade.
"""
function value_and_gradient end

"""
    active_keys(m::AbstractHLOModule) -> Tuple{Vararg{Symbol}}

Input keys that carry a gradient. Fixed at construction: the activity split is baked into the
traced program.
"""
function active_keys end

"""
    output_keys(m::AbstractHLOModule) -> Tuple{Vararg{Symbol}}

Keys `forward` produces. Recorded at construction by running the compiled forward once on the
prototypes — the only way to know them without asking the caller to declare them.
"""
function output_keys end

"""
    ct_keys(m::AbstractHLOModule) -> Tuple{Vararg{Symbol}}

Output keys the compiled VJP seeds.
"""
function ct_keys end

"""
    seedable_keys(m) -> Tuple{Vararg{Symbol}}

Output keys a cotangent can usefully be placed on, i.e. whose seed reaches the features through the
compiled backward. Defaults to [`ct_keys`](@ref); a model whose backward walks a composite of entries
(so that `ct_keys` of the last entry is not the whole story) overrides it. A loss that depends on an
output outside this set is rejected by [`loss_cotangent`](@ref) instead of silently getting zero.
"""
seedable_keys(m) = ct_keys(m)

"""
    ct_zeros(m::AbstractHLOModule) -> NamedTuple

Device-resident zero cotangents over [`ct_keys`](@ref), used to fill a seed slot that nothing
downstream contributed to.
"""
function ct_zeros end

(m::AbstractHLOModule)(inputs::NamedTuple, ps, st) = forward(m, inputs, ps, st)

"""
    compile_backward(m::AbstractHLOModule, inputs, ps, st, ct; compile_options=Reactant.CompileOptions())

Compile `m`'s VJP thunk if it does not have one, returning a module `backward` can be called on.
**Idempotent**: if `m` already has a VJP (it was built with `compile_backward = true`, the
constructor default), returns `m` unchanged — no recompile, no new object.

This is the "upgrade a forward-only build" operation, for exactly the case a forward-only build
exists for: compiling both directions can be prohibitively expensive, or even hang outright for
some layers (the reverse pass of a rolled, chunked attention loop is one), so a caller builds forward-only first and calls this only
once it actually needs a gradient.

Not a true in-place upgrade: neither `CompiledHLOModule` nor `CompiledHLOStack` retains its
prototype `inputs`/`ps`/`st`/`ct` past construction (a compiled thunk doesn't need them, so keeping
them would only cost memory), so this needs them handed back in. **They must be the same
prototypes** — same shapes, same active/differentiable split — the module was originally built
with; anything else traces a VJP for a different program than the one `forward` runs.

Only implemented for concrete `AbstractHLOModule` types that have a `compile_backward` CONSTRUCTOR
kwarg to begin with (`CompiledHLOModule`, `CompiledHLOStack`) — not a required part of the
interface, so a type that does not support it raises the ordinary `MethodError` rather than
something bespoke.
"""
function compile_backward end

"""
    compile(model, inputs, ps, st; dev = Lux.reactant_device(), kwargs...) -> (m, ps_d, st_d)

Compile `model` for inputs shaped like `inputs` and put its parameters on the device, once: `m` is the
[`CompiledHLOModel`](@ref) and `ps_d`, `st_d` are the parameters and state it runs with
([`prepare_params`](@ref) of `ps`, `st`), so that

    m, ps_d, st_d = compile(model, inputs, ps, st)
    out, st_d = predict(m, inputs_d, ps_d, st_d)

moves nothing per call. `inputs` only provides shapes and types; a compiled model is specialised to them.

A generic function: this package cannot know how to build a model it has never seen, so the package that owns a Lux
model adds a method for its type (`compile(::MyModel, …)`) that calls the model's own builder and
`prepare_params`. Extra keywords are the builder's (`chunk_size`, `precision`, …). Unrelated to
`Reactant.@compile`, which compiles a function.
"""
function compile end
