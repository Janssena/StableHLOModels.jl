# Compile time

Compile time, not run time, is what limits big models, so this page records what is known about where it
goes and what can be cached. The numbers are CPU measurements on one machine (Reactant 0.2.291); treat
them as orders of magnitude.

## What dominates

A Julia-traced model pays three costs: Julia tracing, Reactant's own pass pipeline (which includes
Enzyme for the VJP), and XLA's backend. Earlier measurements of a Julia-defined AlphaFold2 put about 90%
in the first two (structure module VJP: 24.8 s pipeline against 2.5 s XLA).

An **imported** module has no Julia tracing, and the exporter has already done the lowering:

| module | build (fwd + VJP) |
|:--|--:|
| 1 attention+MLP block (width 128, 64 tokens, 25 KiB MLIR) | 0.27 s |
| 4 blocks in one module | 0.49 s |
| 8 blocks in one module | 0.83 s |

Replaying one block `K` times, as [`CompiledHLOStack`](@ref) does, costs the first row regardless of
depth. For a tiny forward compile the Reactant pipeline and XLA each take about half. See
`scripts/compile_scaling.jl`.

This is why a monolithic export hurts: BindCraft2 reports about 60 s to compile each new prediction shape, and
an earlier experiment found that a 48-block Evoformer exported as a single module hung XLA. Export the
repeated block instead.

## Persistent caches elsewhere

- **JAX** has a persistent compilation cache. It stores final executables keyed on the HLO, flags, jaxlib
  version and device; tracing and lowering are redone each run. It only stores entries that took at least
  a second to compile.
- **BindCraft2**'s "compile cache" is that JAX cache, kept per GPU model (an executable is not portable
  across cards), at roughly 60 s to compile and 1.5 s to read back per prediction shape. Nothing in its
  documentation indicates that it caches lowered StableHLO. What it adds is **length bucketing**: sequence
  lengths are padded to a multiple of 32 so only a few shapes are ever compiled, and the next length
  is compiled in the background.
- **torch_xla** has `initialize_cache(path)`, which is the same idea.

## What Reactant offers

- `Reactant.PersistentCompileCache` only wires XLA's GPU autotune and kernel caches; it does nothing on CPU.
- `@compile` is not memoized across calls.
- Executables **can** be serialized with the raw bindings `MLIR.API.PjRtLoadedExecutableSerialize` and
  `PjRtClientLoadSerializedExecutable`: on the CPU client a 5 KB executable was written, then loaded in a
  fresh process in 7 ms (22 ms to compile) with identical outputs (`scripts/executable_roundtrip.jl`).
  Untested on GPU and Metal. Reactant's own thunk (what `@compile` returns) cannot be serialized as it is,
  because its wrapper code lives in a process-global table. The [compile store](compile_store.md) stores
  that code next to the executable and registers it again on load.

## What this means

- The [compile store](compile_store.md) keeps compiled programs between sessions. It is opt-in: for
  imported blocks it saves only a fraction of a second per block. It matters for large Julia-defined models,
  very large single modules and GPU backends, where XLA's share grows.
- For a varying sequence length the practical tool is the one BindCraft2 uses: pad to a bucket and mask, so
  one compiled chunk serves many lengths. Reactant has no dynamic shapes, and a symbolic-shape export only
  saves tracing, not compilation.
