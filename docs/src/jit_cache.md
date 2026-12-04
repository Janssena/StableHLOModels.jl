# Faster first builds: the JIT cache

Building a [`CompiledHLOModule`](@ref) or [`CompiledHLOStack`](@ref) spends most of its time in Julia
compiling the code that Reactant and Enzyme run to trace it, and **every new process pays that again**.
One imported transformer block (see [Python models](python.md)) takes about 25 s for its first build and
0.35 s for the second; a large Julia-defined model takes minutes.

[`precompile_models`](@ref) builds a cache of that JIT once, for one environment. Every later session in
that environment loads it automatically:

| first build of an imported PyTorch block (CPU) | seconds |
|:--|--:|
| without the cache | 24.9 |
| with the cache | 0.6 |

The outputs are bit-identical.

## Usage

Run it once, explicitly, in the environment you work in:

```julia
using StableHLOModels
precompile_models(; script = "warmup.jl")   # once: builds the cache, a few minutes
```

It is a function rather than part of `Pkg.precompile` on purpose. A build takes minutes per model and
needs a working Reactant device, so it must not run, or fail, as a side effect of `Pkg.add` on a machine
without one (a login node, CI). On a cluster, run it on the node type you compute on.

After building, every session that loads this environment picks the cache up when `StableHLOModels`
finishes loading. Whenever **any** package in the environment changes, the cache is reported as out of date
and is not used; it is never rebuilt behind your back. Run `precompile_models` again.

## What to warm up

A cache holds the code that was compiled while it was built, so it should run what you run. In practice
that is: build the module the way you really build it (same layer type, keywords and element type), run
`forward` once, and `backward` once if you differentiate. Sizes can be tiny, because the cache is keyed on
types, not sizes; use a `depth` of at least 2 for a stack. Building is almost all of the cost (about 24 s of
the first build of an imported block, against 0.3 s for its first `forward`).

There are two ways to say so, and they combine in one `precompile_models` call. The cache is built in a
fresh process, so what it runs must be loadable there: a file, or a method in a package.

**1. A script.** `warmup.jl` builds and runs your model once on a tiny input. It is included inside the cache
package, so it may use any direct dependency of the environment, and it sees `BACKWARD::Bool`:

```julia
src = StableHLOModels.StableHLOSource("block.stablehlo")
dev = Lux.reactant_device()
ps, st = StableHLOModels.load_params(src; dev)
x() = (; x = dev(zeros(Float32, 8, 4)))
ct  = (; y = dev(zeros(Float32, 8, 4)))
m = StableHLOModels.CompiledHLOModule(src, x(), ps, st, ct; compile_backward = BACKWARD)
StableHLOModels.forward(m, x(), ps, st)
BACKWARD && StableHLOModels.backward(m, x(), ps, st, ct)
```

Run it with `precompile_models(; script = "warmup.jl")`. The script is a file in your project, so it is
versioned and shared with it. It works for any model, including a layer defined in a script, and for
host-side code around the model.

**2. A package workload.** A package that builds on StableHLOModels adds one method per model, typically from
its StableHLOModels extension, and `precompile_models(:mymodel)` (or no arguments, for every available model)
runs it. This is how a model package warms up the host-side code around its model, such as a sampler or a
recycling loop:

```julia
StableHLOModels.precompile_workload(::StaticSymbol{:mymodel}; backward::Bool) = ...
```

A workload is the same warm-up as a script, written as a method so that it ships with the model. It is found
in the cache build because the project's own package, and every direct dependency, is loaded there.

See [`StableHLOModels.precompile_workload`](@ref) and [`StableHLOModels.available_models`](@ref). The cache
build runs in a fresh process, so a workload that depends on a session setting made through a setter (a
data directory, say) can pass it on with [`StableHLOModels.register_build_env!`](@ref).

## Build the cache for the precision you run

**A cache is specialised on the element type.** The code Reactant and Enzyme run to trace a model is compiled
for the types it saw, and `Float16` and `Float32` arrays are different types. A cache built for `Float32`
therefore saves only the part of the Julia compile that does not depend on the element type. Measured on
AlphaFold2 (`model_3`, forward only, Metal, first build at 10 residues):

| `Float16` model, first build | seconds |
|:--|--:|
| no cache | 273.8 |
| cache built for `Float32` | 218.3 |
| cache built for `Float16` | 28.4 |

The last row is the same as a `Float32` model on a `Float32` cache (26.5 s). A `Float32` cache gave the
`Float16` model about 20 %, and a matching one about 10×. Later sizes in the same session take 5–8 s in every
row.

So name every precision you will run:

```julia
precompile_models(:alphafold2; precisions = (Float32, Float16))   # one cache holding both
```

Each model package decides which precisions its model supports; an unsupported one is skipped, with a note.
Building both roughly doubles the build time. A `script` sees the tuple as the global `PRECISIONS` and should
build its model once for each element type in it. `precisions` defaults to `(Float32,)`, so a `Float16`
session gets the weak benefit above unless you ask for it.

**Name them in one call.** There is one cache per environment, and every `precompile_models` call replaces it.
Running `precompile_models(...; precisions = (Float16,))` after one for `Float32` leaves only `Float16`
warm; the earlier cache is no longer valid. This holds even if you point `STABLEHLOMODELS_CACHE_DIR` at a
different directory for each call, because a cache is tied to the environment it was built for.

The same specialisation applies to anything else that changes the traced code. Measured on Metal, a cache
built with the fused attention kernel off still cut a kernel-on model's first build from over 220 s to
31–38 s, but that build is about 6–8 s slower than the same model with the kernel off, because the Julia code
that emits the kernel call is not in the cache. A cache with the kernel on could not be built from a CPU
cache-building process, because the device kernel backend is not loaded there.

## Notes

- **Why a cache per environment.** Julia discards cached native code as soon as a package loaded *later*
  adds a method that code could dispatch to, and the tracer is invalidated by very ordinary packages. So the
  cache is a generated package, `StableHLOModelsCache`, that depends on every direct dependency of your
  environment and runs the workloads during its own precompilation. Consequently, loading it loads all of
  them; set `STABLEHLOMODELS_CACHE=off` for a session that should not.
- **Flags.** A cache built at default flags also serves `-O0` sessions, not the other way round.
- **Clusters.** The cache is compiled for the building machine's CPU. If compute nodes differ, build on one,
  or export one multi-target `JULIA_CPU_TARGET` for the whole depot. `cpu_target` only sets the target of
  the cache image itself, and the building session cannot load a `cpu_target` cache.
- **Environment variables.** `STABLEHLOMODELS_CACHE=off` disables loading; `STABLEHLOMODELS_CACHE_DIR` moves
  the caches (default `<depot>/stablehlomodels/model_cache`).
- **Removing.** `StableHLOModels.clear_cache()`.
- **What is not cached.** Each compiled model's calling code is generated fresh in every process.
