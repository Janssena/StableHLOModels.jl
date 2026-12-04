"""
    StableHLOModels

Compile one piece of a Lux model to StableHLO once, then run it — forward or reverse — as many
times as the architecture needs.

Two measured facts about Reactant motivate this package:

  * **Compile time, not run time, is the binding constraint.** A single-pass compile of a whole
    deep model can fail to finish; a compile of a few blocks costs seconds. Since a deep stack is the
    *same* block repeated, one compiled chunk serves every layer of it.
  * **Reverse mode is memory-bound.** A single-pass VJP over a deep stack keeps every block's
    activations live. Crossing the chunk boundary by hand bounds the live set to one chunk, at the
    cost of storing (or recomputing) the chunk inputs.

Three concrete types over one interface:

| type                     | what it is                                                        |
|:-------------------------|:------------------------------------------------------------------|
| [`CompiledHLOModule`](@ref) | one compiled layer, run once                                    |
| [`CompiledHLOStack`](@ref)  | an `M`-block chunk compiled once, replayed `K` times (depth `M*K`) |
| [`CompiledHLOModel`](@ref)  | a named sequence of the above, `Lux.Chain`-style                |

All three implement `forward` / `backward` / `active_keys` / `output_keys` / `ct_keys` /
`ct_zeros`, so they nest: a `CompiledHLOModel` entry may itself be any `AbstractHLOModule`.

# Where the architectures live

This package is architecture-agnostic and depends on no model package. A particular model's
assembly — the factory that builds its entries, the glue that chains them, and the whole-model `predict` /
`backward` methods dispatched on its `CompiledHLOModel{StaticSymbol{:name}}` — lives in a
**package extension of that model's package** (the model packages of
[BioFold.jl](https://github.com/Janssena/BioFold.jl) are an example). Loading this package alongside the
model package is what brings the extension into scope.

The dependency therefore runs model → StableHLOModels: the glue needs the model's own layers, and
nothing here needs to know a model exists.
"""
module StableHLOModels

using Enzyme: Enzyme, Reverse, Const
using Lux: Lux
using Random: Random, AbstractRNG
using Reactant: Reactant, @compile
using SafeTensors: SafeTensors
using Serialization: Serialization
using Static: Static, StaticBool, StaticSymbol, True, False, static
using TOML: TOML
using UUIDs: UUIDs, UUID, uuid5

export AbstractHLOModule, CompiledHLOModule, CompiledHLOStack, CompiledHLOModel
# Public but not exported: the stack's plain-layer constructor, and build-time instrumentation that model
# packages fill and read. Reach them as `StableHLOModels.COMPILE_TIMES` etc.
public compiled_hlo_stack, PROBE_SECONDS, COMPILE_TIMES, reset_compile_times!
export forward, backward, value_and_gradient, compile, compile_backward, active_keys, output_keys,
    ct_keys, ct_zeros, loss_cotangent, seedable_keys
export entry_names, entries, entry, model_name, chunk_size, output_shapes, hlo_precision, prepare_params

# Per-environment cache of the Julia JIT behind the compiled models (see `src/model_cache.jl`)
export precompile_models
public precompile_workload, supports_precision, available_models, load_cache, clear_cache, model_cache_dir,
    register_build_env!

# On-disk store of compiled programs (see `src/compile_store.jl`)
public enable_compile_store!, disable_compile_store!, compile_store_dir, compile_store_stats, clear_compile_store!,
    register_compile_store_key!

# Shape buckets and padding (see `src/bucketing.jl`)
export BucketedModel, PadSpec, ShapeLadder, check_padding_invariance, save_buckets, load_buckets
public pad_spec, pad_inputs, unpad_outputs, real_dims, bucket_for, choose_bucket, declare_buckets!, built_buckets,
    declared_buckets, warm!

# Saving and loading (see `src/save.jl`)
export HLOBuildSpec, ArraySpec, build_hlo, spec_kind, materialize_inputs, versioned_packages
export save_hlo, load_hlo, load_hlo_spec, load_hlo_manifest

# Importing StableHLO authored elsewhere (see `src/hlo_import.jl`)
export StableHLOSource, HLOArg, HLOResult, load_params, save_stablehlo
export export_torch, export_torch_stack, export_jax
export rewrite_stablehlo, rewrite_topk, rewrite_sort

include("interface.jl")
include("utils.jl")
include("loss_cotangent.jl")
include("module.jl")
include("stack.jl")
include("model.jl")
include("bucketing.jl")
include("bucket_store.jl")
include("thunk_call.jl")
include("compile_store.jl")
include("save.jl")
include("rewrites.jl")
include("hlo_import.jl")
include("model_cache.jl")

function __init__()
    _init_model_cache()
    _init_compile_store()
end

end # module StableHLOModels
