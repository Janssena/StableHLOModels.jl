<p align="left">
  <a href="https://github.com/Janssena/StableHLOModels.jl/actions/workflows/test.yml"><img src="https://github.com/Janssena/StableHLOModels.jl/actions/workflows/test.yml/badge.svg?branch=main" alt="CPU tests"></a>
  <a href="https://janssena.github.io/StableHLOModels.jl/stable/"><img src="https://img.shields.io/badge/docs-stable-blue.svg" alt="Documentation (stable)"></a>
  <a href="https://janssena.github.io/StableHLOModels.jl/dev/"><img src="https://img.shields.io/badge/docs-dev-blue.svg" alt="Documentation (dev)"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT license"></a>
  <a href="https://julialang.org"><img src="https://img.shields.io/badge/Julia-1.12%20(%E2%89%A5%201.11)-9558B2?logo=julia&logoColor=white" alt="Julia 1.12, requires 1.11 or newer"></a>
</p>

# StableHLOModels.jl

<p align="center">
  <img src="assets/logo.svg" alt="StableHLOModels.jl logo" width="250">
</p>

**Compile large machine learning models to StableHLO one piece at a time, then run and differentiate them from Julia.**

StableHLOModels.jl works with [Lux.jl](https://github.com/LuxDL/Lux.jl) models, and with models exported from
PyTorch or JAX. It compiles them with [Reactant.jl](https://github.com/EnzymeAD/Reactant.jl) and gives you
back objects that you call forward and backward like any other model.

## Why this package?

Reactant turns Julia code into [StableHLO](https://github.com/openxla/stablehlo), a portable description of a
tensor program, which the [XLA](https://github.com/openxla/xla) compiler turns into fast code for your
hardware. The simplest way to use it is to compile your whole model at once. For large models, that runs into
two problems:

- **Compiling takes too long.** Compile time grows with the size of the program, and compiling a whole deep
  model in one go can fail to finish.
- **Training and gradients take too much memory.** A single backward pass over a deep model keeps the
  intermediate results of every layer alive at once.

Deep models are usually the same block repeated many times (the layers of a transformer, for example). So this
package compiles **one block, or a few, once** and replays that program for every layer, each with its own
weights. In the backward pass it walks the chunks in reverse, so only one chunk's intermediate results are
live at a time (plus the saved input of each chunk, which you can also thin out with `checkpoint`).

**You may not need it** if your model is small enough to compile quickly and to differentiate within your
memory you could choose to stick with plain Reactant. However, there are still some benefits working within
the StableHLOModels world, such as reducing the number of model compiles (through N-bucketing for example) or
allowing you to precompile your model so that traces in a fresh process are a lot faster!

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/Janssena/StableHLOModels.jl")
Pkg.add("Lux")
```

Julia 1.11 or newer is required.

## Quick start

A model with 24 identical blocks, compiling only one of them:

```julia
using StableHLOModels, Lux, Random

dev = reactant_device()
block() = Dense(16 => 16, tanh)

# A "deep" model: the same block 24 times, each with its own weights
model = Chain([block() for _ in 1:24]...)
ps, st = dev(Lux.setup(Xoshiro(0), model))

x  = dev(randn(Xoshiro(1), Float32, 16, 8))    # example input
ct = dev(ones(Float32, 16, 8))                 # example output cotangent, for the backward pass

# Compile ONE block, and replay it 24 times
stack = CompiledHLOStack(Chain(block()), x, ps, st, ct;
    depth = 24, ps_path = (), ps_key = i -> Symbol("layer_", i))

y, _ = forward(stack, x, ps, st)
grads = backward(stack, x, ps, st, ct)         # grads.dinputs, grads.dps
```

- The example arrays fix the shapes and element types that are compiled. A different shape needs a new compile.
- `ct` (the cotangent) is the gradient of your loss with respect to the output. `backward` carries it back to
  the inputs (`dinputs`) and the parameters (`dps`).
- `ps_path` and `ps_key` say where each block's weights are inside `ps`. Here a `Chain` stores them directly,
  as `layer_1` … `layer_24`.

## The building blocks

| Type | Use it for |
|:--|:--|
| `CompiledHLOModule` | one layer or sub-model, compiled and run once per call |
| `CompiledHLOStack` | a repeated block: one compiled chunk, replayed for every layer |
| `CompiledHLOModel` | several of the above run in sequence |

All three share one interface (`forward` / `backward` / `active_keys` / `output_keys` / `ct_keys` /
`ct_zeros`) and can be nested. Model packages put their full assemblies in package extensions, as BioFold.jl
does.

## Models from PyTorch and JAX

`CompiledHLOModule` and `CompiledHLOStack` also accept a `StableHLOSource`: a model exported from PyTorch
(`torch.export` + torchax) or JAX (`jax.export`). The export is a folder holding the program, the weights and
a description of its inputs and outputs. Everything above (`forward`, `backward`, chunked replay, nesting)
works the same way, and **Python is not needed to run it**.

```julia
using PythonCall, StableHLOModels     # PythonCall only to export; a saved export needs no Python
import StableHLOModels: Lux

src = export_torch(torch_module, (example_x,), "block.stablehlo"; input_names = [:x], output_names = [:y])
ps, st = load_params(src; dev = Lux.reactant_device())
m = CompiledHLOModule(src, (; x), ps, st, (; y))
```

See the [Python models](https://janssena.github.io/StableHLOModels.jl/dev/python/) page.

## Stop waiting for your model compiles

Compiling tends to take a while, mostly the first time you run a model in each new Julia session. StableHLOModels ships with three tools to help, and you
can combine them:

| Tool | What it saves | How to turn it on |
|:--|:--|:--|
| [JIT cache](https://janssena.github.io/StableHLOModels.jl/dev/jit_cache/) | Julia's own compilation during the first build | `precompile_models(; script = "warmup.jl")`, once per environment |
| [Compile store](https://janssena.github.io/StableHLOModels.jl/dev/compile_store/) | recompiling a program you compiled in an earlier session | `enable_compile_store!()` |
| [Shape buckets](https://janssena.github.io/StableHLOModels.jl/dev/buckets/) | a new compile for every new input size | `BucketedModel` |

Some measured examples, on CPU:

- **JIT cache:** the first build of an imported transformer block drops from about 25 s to under a second.
  `script` names a file that builds and runs your model on a tiny input.
- **Compile store:** building AlphaFold2 ([BioFold.jl](https://github.com/Janssena/BioFold.jl)) and running it once in a fresh session drops from 242 s to 92 s, and
  to 32.5 s together with the JIT cache.

The JIT cache is specialised on the element type, so build it for the precision you run: `Float32`
cache does a `Float16` model a modest benefit, but a dedicated `Float16` cache is a lot faster. Name every required precision in one call,
`precompile_models(:my_model; precisions = (Float32, Float16))`; a later call replaces the earlier cache.

The [Compile time](https://janssena.github.io/StableHLOModels.jl/dev/compile_time/) page records where the
time goes.

## Status

The package is still under active development. `save_hlo` / `load_hlo` (checkpointing) are **experimental
and only partially tested**. A checkpoint is a reproducible rebuild, not a compile cache: loading it compiles,
unless the compile store (`enable_compile_store!`) holds the programs. See the `TODO(save_hlo)` note in
`src/save.jl`.

## License

MIT
