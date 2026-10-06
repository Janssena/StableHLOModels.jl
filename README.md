# StableHLOModels.jl

Helpers for compiling large [Lux.jl](https://github.com/LuxDL/Lux.jl) models to StableHLO with
[Reactant.jl](https://github.com/EnzymeAD/Reactant.jl) **in chunks** rather than in one go.

- Compile time, not run time, is the binding constraint: a deep stack is one block repeated, so one
  compiled chunk is replayed for every layer.
- Reverse mode is memory-bound: crossing the chunk boundary by hand bounds the live activations to
  one chunk.

`CompiledHLOModule`, `CompiledHLOStack` and `CompiledHLOModel` share one interface
(`forward` / `backward` / `active_keys` / `output_keys` / `ct_keys` / `ct_zeros`) and nest.

The package is architecture-agnostic. Model assemblies live in package extensions of the model
packages (e.g. `LuxAlphaFold2StableHLOModelsExt`); `BioFoldCoreStableHLOModelsExt` adds
`CompiledHLOStack(::BioFoldCore.LayerStack, …)`.

## Status

`save_hlo` / `load_hlo` (checkpointing) are **experimental and only partially tested**. A load
recompiles; it is a reproducible rebuild, not a compile cache. See the `TODO(save_hlo)` note in
`src/save.jl`.
