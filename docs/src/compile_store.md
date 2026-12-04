# Skipping the compile: the compile store

The [JIT cache](jit_cache.md) removes the Julia compile from a first build, and
[buckets](buckets.md) reduce how many distinct shapes you compile. What is left is the compile of each
shape. The **compile store** is an opt-in, on-disk store of the compiled programs themselves, so a later
session building the same model for the same shapes skips it:

```julia
using StableHLOModels
enable_compile_store!()          # or set STABLEHLOMODELS_COMPILE_STORE=<dir> in the environment
```

From then on every program a [`CompiledHLOModule`](@ref) or [`CompiledHLOStack`](@ref) compiles is looked up
in the store first and saved there after a miss.

Measured on AlphaFold2 (`model_3`, 13 residues, forward and backward, CPU, fresh Julia processes; the 12
stored programs take 16 MB):

| build, then first forward | build | first forward | total |
|:--|--:|--:|--:|
| neither cache | 204.5 s | 17.6 s | 242 s |
| store only, hit | 43.3 s | 29.2 s | 92 s |
| JIT cache only | 33.3 s | 11.1 s | 54.5 s |
| JIT cache + store, hit | 10.5 s | 11.7 s | 32.5 s |

The outputs are identical in every row. A miss costs a little more than a plain build (about 5 s here, to
keep and write the program).

## Two tiers

* **Executable.** Where the backend can serialize executables (CPU can), the XLA executable itself is stored
  with the Julia call code Reactant generated for it, and a hit skips tracing *and* the XLA compile.
* **Traced module.** Otherwise (the jax-mps Metal plugin answers "Serialize not implemented") the traced
  MLIR text is stored and XLA compiles it on load. A hit skips tracing and the MLIR passes only. Works on
  every backend.

## What a hit means, and when you get a miss

A wrong hit would be a silent wrong answer, so the key is conservative, and a miss is cheap. It contains
the Julia, Reactant and Reactant_jll versions, the device the arguments are on (backend, ordinal and model), the
host CPU and its features (so a depot shared by unlike machines keeps separate entries), the `CompileOptions`,
every argument described
by value (down to the fields of the layer structs, where Lux keeps hyperparameters such as an `epsilon`), the
build id of **every loaded package** (so editing any package, including a layer's forward method, is a miss,
as with the JIT cache), and anything registered with
[`StableHLOModels.register_compile_store_key!`](@ref), for global state the trace reads that is not in the
arguments, such as a selected attention kernel.

What it cannot key is **not stored**: a layer type defined in `Main` or in a script or REPL `module`, a view or
reshape of a device array in the arguments, or a package loaded with `include`.
Those compile normally; [`StableHLOModels.compile_store_stats`](@ref) counts them as `skipped`. A stored
entry that fails to load warns, compiles instead and is replaced.

!!! warning "Revise"
    Code that Revise changes in a running session keeps its package's build id, so the store would return
    the program compiled from the old code. Do not enable the store while editing a model's code with Revise.

## What it does not cover

* The small per-shape programs Reactant compiles by itself when host code touches device arrays. A model's
  first call at a new size spends about 10 s on four of them (AlphaFold2), and they do not pass through here.
* Sharded programs and non-PJRT clients: compiled normally.
* A store is tied to the exact package set. Change any package and the old entries are never hit again;
  [`StableHLOModels.clear_compile_store!`](@ref) deletes them.

`precompile_models` ignores the store while it builds its cache, since a workload that did not trace would
leave nothing worth caching.
