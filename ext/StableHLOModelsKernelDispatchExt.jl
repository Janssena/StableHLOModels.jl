module StableHLOModelsKernelDispatchExt

# With KernelDispatch loaded, every program StableHLOModels compiles can go through `KernelDispatch.compile_traced`
# (what `KernelDispatch.@compile` calls). A program without kernel ops under autodiff is compiled by Reactant exactly
# as before; one whose forward or backward entry differentiates through a kernel op compiles too, instead of
# throwing, each kernel call differentiated by the op's own `backward`.

using StableHLOModels: StableHLOModels
using KernelDispatch: KernelDispatch

# Calling a `compile_autodiff` program
#
# Such a program is not a `Thunk` but a `CompiledAutodiff` around one. It gets the same treatment as a `Thunk`
# (`src/thunk_call.jl`): the inner thunk's body is translated and run, and what its own call method does around that thunk is
# repeated here (KernelDispatch, `ext/KernelDispatchReactantExt/autodiff/program.jl`). All of it is internal to
# KernelDispatch, so anything unexpected leaves the program on its own call.

const _AUTODIFF_FIELDS = (:thunk, :text, :nin, :inrev, :outrev, :out_template, :nout, :writeback)

# `(call, R)` for `CompiledProgram`; each `nothing` where it is not available.
function _autodiff_program(@nospecialize(c))
    E = Base.get_extension(KernelDispatch, :KernelDispatchReactantExt)
    (
        !isnothing(E) && isdefined(E, :CompiledAutodiff) && c isa E.CompiledAutodiff && 
        fieldnames(typeof(c)) == _AUTODIFF_FIELDS
    ) || return (nothing, nothing)

    body = StableHLOModels._call_body(c.thunk)
    program = isnothing(body) ? nothing : StableHLOModels._translate(body)
    isnothing(program) && return (nothing, nothing)
    
    inner = StableHLOModels._result_type(body)
    R = isnothing(inner) ? nothing : _filled_type(E, c.out_template, inner)
    return (_autodiff_call(E, program), R)
end

_autodiff_call(E::Module, program::Tuple) = (@nospecialize(c), @nospecialize(args)) -> _run_autodiff(E, program, c, args)

# `(c::CompiledAutodiff)(args...)`
function _run_autodiff(E::Module, program::Tuple, @nospecialize(c), @nospecialize(args::Tuple))
    flat = first(E._flatten(args, E.is_concrete))
    length(flat) == c.nin || return c(args...)                   # raises its own error
    res = StableHLOModels._run_body(program, c.thunk, (c.text, flat, c.inrev, c.outrev))
    for (j, i) in c.writeback
        copyto!(flat[i], res[j])
    end
    return E._fill(c.out_template, res[1:c.nout])
end

# The type of `E._fill(template, results)`, `results` being of type `T`; `nothing` for a template holding anything but
# tuples, named tuples, result leaves and constants.
function _filled_type(E::Module, @nospecialize(template), T::Type)
    template isa E.LeafRef && return fieldtype(T, template.i)
    template isa Union{Nothing,Number,Symbol,AbstractString} && return typeof(template)
    template isa Union{Tuple,NamedTuple} || return nothing
    types = Any[_filled_type(E, v, T) for v in values(template)]
    any(isnothing, types) && return nothing
    return template isa Tuple ? Tuple{types...} : NamedTuple{keys(template),Tuple{types...}}
end

function __init__()
    StableHLOModels.OTHER_PROGRAMS[] = _autodiff_program
    StableHLOModels.TRACED_COMPILE[] = KernelDispatch.compile_traced
    return nothing
end

end
