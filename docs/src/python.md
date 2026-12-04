# Python models

[`CompiledHLOModule`](@ref) and [`CompiledHLOStack`](@ref) accept a [`StableHLOSource`](@ref) in place of
a Lux layer, so a model written in PyTorch or JAX gets the same `forward` / `backward` / chunked replay
as a Julia one, with no Python at run time.

```julia
src = StableHLOSource("block.stablehlo")           # a bundle written by an exporter
ps, st = load_params(src; dev = Lux.reactant_device())

m = CompiledHLOModule(src, (; x), ps, st, (; y))   # same keywords as for a layer
out, _ = forward(m, (; x), ps, st)
g = backward(m, (; x), ps, st, (; y = ct))          # (; dinputs, dps)
```

## Routes from Python

| route | how | notes |
|:--|:--|:--|
| PyTorch (`torch.export` + [torchax](https://github.com/google/torchax)) | [`export_torch`](@ref) | the route used by the tests |
| a stack of identical PyTorch blocks | [`export_torch_stack`](@ref) | exports ONE chunk plus every block's weights |
| JAX (`jax.export`) | [`export_jax`](@ref) | weights are the leaves of a params pytree |
| any other StableHLO text | `StableHLOSource(text; weights, inputs, outputs)` | e.g. from `torch-mlir` |

`torch_xla`'s StableHLO exporter is not supported: its README announces that the project is deprecated
and will be archived. Exports must have static shapes.

The exporters live in [`python/stablehlo_models_export.py`](https://github.com/Janssena/StableHLOModels.jl/blob/main/python/stablehlo_models_export.py)
and need nothing from Julia, so a bundle can be written from a plain Python session. From Julia,
`using PythonCall` activates them (point `JULIA_PYTHONCALL_EXE` at a Python with the requirements in
`python/requirements.txt`):

```julia
using PythonCall, StableHLOModels
torch = pyimport("torch")
mod = torch.nn.Sequential(torch.nn.Linear(6, 12), torch.nn.GELU(), torch.nn.Linear(12, 6))
src = export_torch(mod, (torch.randn(4, 6),), "mlp.stablehlo"; input_names = [:x], output_names = [:y])
```

## The bundle

A directory: `module.mlir` (StableHLO text, `main(weights..., inputs...)`), `weights.safetensors`
(keyed by dot-joined state-dict path) and `manifest.toml` (the ordered signature). Weights are
**arguments**, not constants: one compile serves any weights of the same shapes, and a block can be replayed
with a different weight slice per layer. [`save_stablehlo`](@ref) writes one from Julia.

A weight named `blocks.block_3.fc.weight` is `ps.blocks.block_3.fc.weight`; an input named `x` is
`inputs.x`; a result named `y` is `outputs.y`. A tensor of shape `S` in PyTorch is a Julia array of
size `S` with the same logical indexing; nothing is transposed, in the graph or at load.

## Stacks

A deep model is one block repeated. Export the block once and replay it:

```julia
src = export_torch_stack(blocks, (x,), "stack.stablehlo"; input_names = [:x], output_names = [:x])
ps, st = load_params(src; dev)            # all blocks' weights, as ps.blocks.block_i.*
s = CompiledHLOStack(src, (; x), ps, st, (; x = ct); depth = length(blocks))
```

`chunk_size = M` exports `M` blocks as one module and replays it `depth ÷ M` times. Memory in reverse
mode is bounded to one chunk, see [`CompiledHLOStack`](@ref). The result names must match the carry
inputs so a chunk's output feeds the next chunk.

## Differentiating exported code

Reverse mode runs Enzyme over the imported StableHLO. Two ops need help, and a bundle read from disk gets
the fixes by default ([`rewrite_stablehlo`](@ref)): `stablehlo.sort` and `topk` (only for `k` equal to
the last dimension, on a rank-3 `(1, L, L)` float32 operand). Exact (erf) GELU produces NaN gradients, so
the exporter exports `nn.GELU` in its tanh form (your module is restored afterwards). A stop-gradient does not survive export: torchax lowers
`.detach()` to an identity op, so Enzyme differentiates straight through it.

## Limitations

- Static shapes only. A different sequence length is a different export (see [Compile time](compile_time.md)
  for padding to buckets).
- Not every ATen op has a torchax lowering; data-dependent control flow does not survive `torch.export`.
- Checkpointing with [`save_hlo`](@ref) records the source as text, but is experimental.
