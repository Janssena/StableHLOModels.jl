module StableHLOModelsPythonCallExt

# Drives `python/stablehlo_models_export.py` through PythonCall: export a live PyTorch / JAX object to a
# bundle and hand back the `StableHLOSource`. The Python module itself has no Julia dependency, so
# the same bundles can be written from a plain Python session too.

using PythonCall: PythonCall, Py, pyimport, pylist, pytuple, pyconvert
using StableHLOModels: StableHLOModels, StableHLOSource

const _PYDIR = joinpath(pkgdir(StableHLOModels), "python")

function _exporter()
    sys = pyimport("sys")
    _PYDIR in (pyconvert(String, p) for p in sys.path) || sys.path.insert(0, _PYDIR)
    return pyimport("stablehlo_models_export")
end

_names(::Nothing) = nothing
_names(ns) = pylist(String.(collect(ns)))
_tuple(x::Py) = x
_tuple(xs) = pytuple(xs)

function StableHLOModels.export_torch(module_::Py, example_inputs, dir::AbstractString;
    input_names=nothing, output_names=nothing, gelu_tanh::Bool=true, force::Bool=false,
    rewrite::Bool=true)

    _exporter().export_torch(module_, _tuple(example_inputs), dir;
        input_names=_names(input_names), output_names=_names(output_names), gelu_tanh, force)
    return StableHLOSource(dir; rewrite)
end

function StableHLOModels.export_torch_stack(blocks, example_inputs, dir::AbstractString;
    chunk_size::Int=1, input_names=nothing, output_names=nothing, gelu_tanh::Bool=true,
    force::Bool=false, rewrite::Bool=true)

    bl = blocks isa Py ? blocks : pylist(blocks)
    _exporter().export_torch_stack(bl, _tuple(example_inputs), dir; chunk_size,
        input_names=_names(input_names), output_names=_names(output_names), gelu_tanh, force)
    return StableHLOSource(dir; rewrite)
end

function StableHLOModels.export_jax(fn::Py, params::Py, example_inputs, dir::AbstractString;
    input_names=nothing, output_names=nothing, force::Bool=false, rewrite::Bool=true)

    _exporter().export_jax(fn, params, _tuple(example_inputs), dir;
        input_names=_names(input_names), output_names=_names(output_names), force)
    return StableHLOSource(dir; rewrite)
end

end # module StableHLOModelsPythonCallExt
