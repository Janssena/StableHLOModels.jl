# Many input sizes: shape buckets

A compiled model is specialised to its input shapes, so **every new size costs a build**. Measured on
AlphaFold2 (CPU, Julia already warm): about 13 s to build for a new length with the backward pass, 5 s
forward-only, and another 10–12 s on the first call at that length. Folding twenty different proteins in
one session pays that twenty times.

A [`BucketedModel`](@ref) compiles a few **padded sizes** (buckets) and sends every input to a suitable
one: the input is padded up to the bucket, run, and the padding is sliced off the outputs.

```julia
using StableHLOModels

bm = BucketedModel(build, ps, st;
                   name = :alphafold2,                 # padding comes from the registered spec, see below
                   run  = (m, ps, st, x; kw...) -> predict(m, x, ps, st; kw...),
                   ladder = ShapeLadder(step = 32))

out = bm(features(target_a); num_recycles = 3)   # 85 residues: compiles the 96 bucket
out = bm(features(target_b); num_recycles = 3)   # 90 residues: reuses it, no build
out = bm(features(target_c); num_recycles = 3)   # 200 residues: compiles the 224 bucket
```

`build(padded_inputs, bucket)` compiles the model for inputs of that shape and is called once per bucket.
`ps` and `st` are moved to the device once and shared by all buckets. The state `run` returns is **not** kept:
every call starts from the same `st`, so a model drawing from an rng in `st` repeats its sample on the same
input unless your `run` supplies fresh randomness.

## Which bucket

[`ShapeLadder`](@ref) decides. Sizes rise in multiples of `step` (or geometrically with `growth > 1`). An
input runs in an already compiled bucket while the wasted work stays within `max_waste`; the cost model is
`(bucket / real)^cost_exponent`, with exponent 2 for a pair-representation model. Past that, the next rung
above the input is compiled instead. The decision is the pure function
[`StableHLOModels.choose_bucket`](@ref), so you can see what it will do without compiling anything.

## How to pad

Padding is only valid if the model's masks keep the padded region inert. Three ways to say how, in
order of precedence:

1. **Your own functions**: `pad(inputs, bucket)`, `unpad(outputs, real)` and `dims(inputs)`, each
   independently optional. You own the padding.
2. **A [`PadSpec`](@ref)**: which axes of which input keys carry a named dimension, which outputs to slice,
   and the fill value of any key that must not be padded with zero.
3. **Nothing**: the spec an architecture registered with [`StableHLOModels.pad_spec`](@ref). A model
   package adds one method; BioFold's AlphaFold2 does (`name = :alphafold2`).

```julia
spec = PadSpec(inputs  = (seq_mask = (N = 1,), target_feat = (N = 2,), pair = (N = (1, 2),)),
               outputs = (positions = (N = 1,),),
               fill    = (aatype = 20,))
```

**Check it.** [`check_padding_invariance`](@ref) runs an input exactly and padded, and compares the
unpadded outputs. For AlphaFold2 (13 residues padded to 16 and to 32, random weights, no recycling) the
largest difference was 5e-4 on atom positions and 0 on the atom mask. It applies to your own `pad`
functions too, and is the thing to run when you write a spec.

## Keeping the bucket set between sessions

```julia
save_buckets("alphafold2_buckets.toml", bm)
# later, in a new session:
bm = load_buckets("alphafold2_buckets.toml", build, ps, st; run = ...)
```

The file records which sizes were compiled, how long each took, and the ladder. It holds neither the
weights (your model package loads those, and [`save_hlo`](@ref) checkpoints them) nor the compiled
programs: `load_buckets` returns the saved sizes as **declared** buckets, so the first input is routed to
a size known to be useful (compiled on first use, or all at once with `warm = true`) and no new size is
invented. To avoid even that compile, see the [compile store](compile_store.md).
