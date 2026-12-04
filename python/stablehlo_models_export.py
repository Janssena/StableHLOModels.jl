"""
stablehlo_models_export: write PyTorch / JAX models as StableHLO *bundles* that StableHLOModels.jl
reads with ``StableHLOSource(dir)``.

A bundle is a directory:

    module.mlir            StableHLO text; ``main(weights..., inputs...) -> results``
    weights.safetensors    every weight, keyed by dot-joined state-dict path ("fc.weight")
    manifest.toml          ordered ``main()`` signature: name, role (weight|input), dtype, shape

Weights stay ARGUMENTS of ``main()`` rather than being baked in as constants, so one compile serves
any weights of the same shapes, and an exported block can be replayed with a different weight slice
per layer (``CompiledHLOStack``).

Entry points
------------
export_torch(module, example_inputs, out_dir, ...)         torch.export -> torchax -> StableHLO
export_torch_stack(blocks, example_inputs, out_dir, ...)   one chunk of a repeated block + all weights
export_jax(fn, params, example_inputs, out_dir, ...)       jax.export of ``fn(params, *inputs)``

Layout: a tensor of shape ``S`` is stored with numpy C-order shape ``S`` and read in Julia as an
array of the same size with the same logical indexing; nothing is transposed.

Known torchax gotchas this module works around (see ``_register_assert_noops``, ``_use_tanh_gelu``):
``aten._assert_*`` ops have no lowering; exact (erf) GELU gives NaN gradients under Enzyme.
JAX runs in x32 by default, so int64 inputs appear as int32 in ``main()``; the manifest records
the dtype ``main()`` actually takes.
"""

import contextlib
import json
import os
import re
import shutil
import uuid

import numpy as np

FORMAT_VERSION = "1"

_ELEM = {
    "f16": np.float16, "f32": np.float32, "f64": np.float64,
    "i8": np.int8, "i16": np.int16, "i32": np.int32, "i64": np.int64,
    "ui8": np.uint8, "ui16": np.uint16, "ui32": np.uint32, "ui64": np.uint64,
    "i1": np.bool_,
}
_NAME = {np.dtype(t): n for n, t in {
    "float16": np.float16, "float32": np.float32, "float64": np.float64,
    "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
    "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32, "uint64": np.uint64,
    "bool": np.bool_,
}.items()}


# ── torchax workarounds ─────────────────────────────────────────────────────────────────────────

def _use_tanh_gelu(module):
    import torch
    for m in module.modules():
        if isinstance(m, torch.nn.GELU):
            m.approximate = "tanh"


@contextlib.contextmanager
def _export_mode(module, gelu_tanh):
    """``module`` in eval mode (and with tanh GELU) for the duration, then as the caller had it."""
    import torch
    training = [(m, m.training) for m in module.modules()]
    gelus = [(m, m.approximate) for m in module.modules() if isinstance(m, torch.nn.GELU)]
    try:
        module.eval()
        if gelu_tanh:
            _use_tanh_gelu(module)
        yield
    finally:
        for m, mode in training:
            m.training = mode
        for m, approximate in gelus:
            m.approximate = approximate


def _register_assert_noops():
    import torch
    from torchax.ops import ops_registry as reg

    def _noop(*a, **k):
        return None

    for op in (torch.ops.aten._assert_async,
               torch.ops.aten._assert_scalar,
               torch.ops.aten.sym_constrain_range_for_size,
               torch.ops.aten._assert_tensor_metadata):
        reg.register_torch_dispatch_op(op, _noop)


# ── reading main()'s signature ──────────────────────────────────────────────────────────────────

def _parse_tensor(body):
    *dims, elem = body.split("x")
    if any(not d.isdigit() for d in dims):
        raise ValueError(f"dynamic or symbolic shape in tensor<{body}>; only static shapes are supported")
    if elem not in _ELEM:
        raise ValueError(f"unsupported element type {elem!r} in tensor<{body}>")
    return tuple(int(d) for d in dims), np.dtype(_ELEM[elem])


def _parse_main(mlir):
    """([(shape, dtype, loc_tag)], [(shape, dtype)]) for ``main``'s arguments and results."""
    line = next((l for l in mlir.splitlines() if "@main(" in l), None)
    if line is None:
        raise ValueError("no @main in the exported module")
    head, _, tail = line.partition("@main(")
    sig, _, res = tail.rpartition("->")
    args = []
    for typ, tag in re.findall(r"tensor<([^>,]*)>\s*loc\(\"([^\"]*)\"\)", sig):
        shape, dt = _parse_tensor(typ)
        args.append((shape, dt, tag))
    results = [_parse_tensor(t) for t in re.findall(r"tensor<([^>,]*)", res)]
    return args, results


# ── writing a bundle ────────────────────────────────────────────────────────────────────────────

def _contig(a, dt=None):
    a = np.asarray(a)
    if dt is not None:
        a = a.astype(dt, copy=False)
    return a if a.ndim == 0 else np.ascontiguousarray(a)


def _toml_str(s):
    return json.dumps(str(s))


def _write_bundle(out_dir, mlir, weight_names, weight_arrays, input_names, output_names,
                  exporter, all_weights=None, force=False):
    from safetensors.numpy import save_file

    if os.path.isdir(out_dir) and os.listdir(out_dir) and not force:
        raise FileExistsError(f"{out_dir} exists and is not empty; pass force=True to overwrite it")

    sig, results = _parse_main(mlir)
    args, used = [], {}
    for shape, dt, tag in sig:
        ms = re.match(r"states\[(\d+)\]$", tag)
        mi = re.match(r"inputs\[0\]\[(\d+)\]$", tag)
        if ms:
            i = int(ms.group(1))
            name, role = weight_names[i], "weight"
            arr = _contig(weight_arrays[i], dt)
            if tuple(arr.shape) != shape:
                raise ValueError(f"weight {name!r}: array {arr.shape} vs main() {shape}")
            used[name] = arr
        elif mi:
            j = int(mi.group(1))
            name, role = input_names[j], "input"
        else:
            raise ValueError(f"cannot classify main() argument tagged {tag!r}; expected states[i] or inputs[0][j]")
        args.append((name, role, dt, shape))

    outs = output_names or [f"out{i}" for i in range(len(results))]
    if len(outs) != len(results):
        raise ValueError(f"main() returns {len(results)} result(s) but {len(outs)} output name(s) were given")

    # The weights file holds every weight offered, not only the ones main() kept (jax prunes unused
    # arguments), so an exported block can be paired with the whole stack's weights.
    if all_weights is not None:
        store = {n: _contig(a) for n, a in all_weights.items()}
    else:
        store = {n: _contig(a) for n, a in zip(weight_names, weight_arrays)}
        store.update(used)

    L =[f'format_version = {_toml_str(FORMAT_VERSION)}',
         'kind = "stablehlo_source"',
         'mlir = "module.mlir"',
         'weights = "weights.safetensors"',
         'func = "main"', "", "[exporter]"]
    for k, v in exporter.items():
        L.append(f"{k} = {_toml_str(v)}")
    for name, role, dt, shape in args:
        L += ["", "[[args]]", f"name = {_toml_str(name)}", f"role = {_toml_str(role)}",
              f"dtype = {_toml_str(_NAME[dt])}", f"shape = {list(shape)}"]
    for name, (shape, dt) in zip(outs, results):
        L += ["", "[[results]]", f"name = {_toml_str(name)}",
              f"dtype = {_toml_str(_NAME[dt])}", f"shape = {list(shape)}"]

    # Written next to the destination and then swapped in, so a failure leaves an existing bundle as it was.
    target = os.path.realpath(out_dir)
    tmp = f"{target}.tmp-{uuid.uuid4().hex}"
    os.makedirs(tmp)
    try:
        with open(os.path.join(tmp, "module.mlir"), "w") as f:
            f.write(mlir)
        save_file(store, os.path.join(tmp, "weights.safetensors"))
        with open(os.path.join(tmp, "manifest.toml"), "w") as f:
            f.write("\n".join(L) + "\n")
        if os.path.isdir(target):
            old = tmp + ".old"
            os.rename(target, old)
            try:
                os.rename(tmp, target)
            except OSError:
                os.rename(old, target)
                raise
            shutil.rmtree(old)
        else:
            os.rename(tmp, target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out_dir


def _versions(*mods):
    out = {}
    for m in mods:
        try:
            out[m.__name__] = getattr(m, "__version__", "unknown")
        except Exception:
            pass
    return out


# ── PyTorch ─────────────────────────────────────────────────────────────────────────────────────

def _named_state(module):
    d = dict(module.named_parameters())
    d.update(dict(module.named_buffers()))
    return {k: v.detach().cpu().numpy() for k, v in d.items()}


def export_torch(module, example_inputs, out_dir, *, input_names=None, output_names=None,
                 gelu_tanh=True, force=False, all_weights=None):
    """
    Export ``module(*example_inputs)`` (torch.export, then torchax) to a bundle in ``out_dir``.

    input_names   names for the inputs (default input0, input1, ...); they become the keys of the
                  ``inputs`` NamedTuple on the Julia side.
    output_names  names for the results (default out0, out1, ...).
    gelu_tanh     export ``nn.GELU`` in its tanh form; the exact erf form gives NaN gradients.
                  ``module`` itself (this and its train/eval mode) is restored afterwards.
    all_weights   optional {name: array} written to weights.safetensors instead of the module's own
                  (used by ``export_torch_stack``).
    """
    import torch
    import torchax
    import torchax.export

    example_inputs = tuple(example_inputs)
    input_names = list(input_names) if input_names is not None else [f"input{i}" for i in range(len(example_inputs))]
    if len(input_names) != len(example_inputs):
        raise ValueError("input_names must match example_inputs")

    _register_assert_noops()
    with _export_mode(module, gelu_tanh):
        ep = torch.export.export(module, example_inputs)
        # `names` is graph_signature.parameters + buffers, in the order of main()'s `states[i]`.
        names, _, _ = torchax.export.exported_program_to_jax(ep, export_raw=True)
        weights, sh = torchax.export.exported_program_to_stablehlo(ep)
    weights = [np.asarray(w) for w in weights]
    names = list(names) + [f"_constant_{k}" for k in range(len(weights) - len(names))]
    return _write_bundle(out_dir, sh.mlir_module(), names, weights, input_names, output_names,
                         {"tool": "torch.export + torchax",
                          **_versions(torch, torchax)}, all_weights=all_weights, force=force)


def export_torch_stack(blocks, example_inputs, out_dir, *, chunk_size=1, input_names=None,
                       output_names=None, gelu_tanh=True, force=False):
    """
    Export a stack of ``len(blocks)`` identical blocks as ONE chunk of ``chunk_size`` blocks plus all
    the weights, for ``CompiledHLOStack(src, ...; depth=len(blocks), chunk_size=chunk_size)``.

    Each block maps its carry to a carry of the same structure: ``block(*carry) -> carry`` (a single
    tensor or a tuple). ``example_inputs`` is the carry. The chunk's weights are named
    ``block_j.<state-dict name>`` and the weights file holds every block's weights as
    ``blocks.block_i.<name>``, the layout ``CompiledHLOStack`` reads from ``ps``. Name the result(s)
    like the carry inputs so the output feeds the next chunk.
    """
    import torch

    blocks = list(blocks)
    if len(blocks) % chunk_size:
        raise ValueError(f"{len(blocks)} blocks is not divisible by chunk_size={chunk_size}")

    class _Chunk(torch.nn.Module):
        def __init__(self, bs):
            super().__init__()
            self.n = len(bs)
            for j, b in enumerate(bs, 1):
                setattr(self, f"block_{j}", b)

        def forward(self, *carry):
            for j in range(1, self.n + 1):
                out = getattr(self, f"block_{j}")(*carry)
                carry = tuple(out) if isinstance(out, (tuple, list)) else (out,)
            return carry if len(carry) > 1 else carry[0]

    all_w = {}
    for i, b in enumerate(blocks, 1):
        for n, a in _named_state(b).items():
            all_w[f"blocks.block_{i}.{n}"] = a
    return export_torch(_Chunk(blocks[:chunk_size]), example_inputs, out_dir, input_names=input_names,
                        output_names=output_names, gelu_tanh=gelu_tanh, force=force, all_weights=all_w)


# ── JAX ─────────────────────────────────────────────────────────────────────────────────────────

def _path_name(path):
    parts = []
    for k in path:
        for attr in ("key", "idx", "name"):
            if hasattr(k, attr):
                parts.append(str(getattr(k, attr)))
                break
        else:
            parts.append(str(k))
    return ".".join(parts)


def export_jax(fn, params, example_inputs, out_dir, *, input_names=None, output_names=None,
               force=False):
    """
    Export ``fn(params, *example_inputs)`` with ``jax.export``. ``params`` is any pytree of arrays
    (a nested dict of weights, say); its leaves become the weights, named by their dot-joined path
    (``{"fc": {"w": ...}}`` gives ``fc.w``).
    """
    import jax

    example_inputs = tuple(example_inputs)
    input_names = list(input_names) if input_names is not None else [f"input{i}" for i in range(len(example_inputs))]
    if len(input_names) != len(example_inputs):
        raise ValueError("input_names must match example_inputs")

    flat, treedef = jax.tree_util.tree_flatten_with_path(params)
    names = [_path_name(p) for p, _ in flat]
    leaves = [l for _, l in flat]

    # The argument names `states` / `inputs` are what the exporter reads back from main()'s locations.
    def func(states, inputs):
        return fn(jax.tree_util.tree_unflatten(treedef, states), *inputs[0])

    exp = jax.export.export(jax.jit(func))(leaves, (example_inputs,))
    return _write_bundle(out_dir, exp.mlir_module(), names, [np.asarray(l) for l in leaves],
                         input_names, output_names, {"tool": "jax.export", **_versions(jax)}, force=force)
