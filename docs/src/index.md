# StableHLOModels.jl

Compile one piece of a [Lux.jl](https://github.com/LuxDL/Lux.jl) model to StableHLO with
[Reactant.jl](https://github.com/EnzymeAD/Reactant.jl) **once**, then run it, forward or reverse, as often as
the architecture needs.

Two measured facts motivate the package:

- **Compile time, not run time, is the binding constraint.** A deep stack is one block repeated, so one
  compiled chunk is replayed for every layer.
- **Reverse mode is memory-bound.** Crossing the chunk boundary by hand bounds the live activations to one chunk.

[`CompiledHLOModule`](@ref), [`CompiledHLOStack`](@ref) and [`CompiledHLOModel`](@ref) share one interface
(`forward` / `backward` / `active_keys` / `output_keys` / `ct_keys` / `ct_zeros`) and nest.

The package is architecture-agnostic: it depends on no model. A model's assembly lives in a package extension
of the model's own package.
