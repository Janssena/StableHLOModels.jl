# A Reactant `Thunk`'s call method is `@generated`: its body is an `Expr` that `Reactant.Compiler.compile` writes for
# that one program, a few statements per buffer, looked up by a tag unique to the session. So every program's call is
# compiled again in every session, tens of seconds for a large one (a diffusion module), and no cache can hold it.
#
# Here the same `Expr` is translated, once per program, into a flat list of calls, and one loop of ordinary code,
# compiled once, runs any such list. Donation, aliasing, preserved arguments and the building of the results are
# Reactant's own functions, in Reactant's own order; only the `XLA.execute_sharded` call (`@generated` per buffer
# count) is replaced by a plain call of the same C function. Anything not recognised here leaves the program on
# `thunk(args...)`, which is always correct.

# Names in a body resolve where Reactant's generated method would resolve them.
const _BODY_SCOPE = Reactant.Compiler

# The body of `thunk`'s call, or `nothing` when it has to be called the usual way.
function _call_body(@nospecialize(thunk))
    C, XLA = Reactant.Compiler, Reactant.XLA
    thunk isa C.Thunk || return nothing
    C.get_isclosure(thunk) && return nothing
    exec = thunk.exec
    (
        exec isa XLA.PJRT.LoadedExecutable && !exec.is_sharded && exec.num_replicas == 1 && exec.num_partitions == 1 &&
        !isnothing(thunk.device)
    ) || return nothing
    # Metal (jax-mps) and other plugins have not been checked.
    lowercase(XLA.platform_name(thunk.client)) in ("cpu", "cuda", "gpu") || return nothing
    return C.__thunk_fwd_body_cache[C.get_tag(thunk)]
end

# `body` as a flat list of calls, `(values, code, out)`: `values` holds every constant and has a free slot for every
# intermediate (slot 1 is `thunk`, slot 2 `args`), each entry of `code` is `(function, arguments, destination)` as slot
# numbers, and `out` is the slot of the result. Names are resolved and types built here, once, so a call does only
# what is left. `nothing` for any form not handled, so nothing can fail halfway through a call.
function _translate(body::Expr)
    values = Any[nothing, nothing]
    code = Tuple{Int,Vector{Int},Int}[]
    locals = Dict{Symbol,Int}(:thunk => 1, :args => 2)
    constants = Set{Int}()
    supported = Ref(true)

    constant(@nospecialize(v)) = (push!(values, v); push!(constants, length(values)); length(values))
    emit(f::Int, a::Vector{Int}) = (push!(values, nothing); push!(code, (f, a, length(values))); length(values))
    emit(@nospecialize(f::Function), a::Vector{Int}) = emit(constant(f), a)
    unsupported() = (supported[] = false; constant(nothing))

    function slot(@nospecialize(x))
        if x isa Symbol
            haskey(locals, x) && return locals[x]
            return isdefined(_BODY_SCOPE, x) ? constant(getfield(_BODY_SCOPE, x)) : unsupported()
        end
        x isa QuoteNode && return constant(x.value)
        x isa GlobalRef && return constant(getfield(x.mod, x.name))
        x isa LineNumberNode && return constant(nothing)
        x isa Expr || return constant(x)
        head, args = x.head, x.args
        head === :quote && return constant(args[1])
        head === :return && return slot(args[1])
        if head === :macrocall
            args[1] in (Expr(:., :GC, QuoteNode(Symbol("@preserve"))), Symbol("@inbounds")) || return unsupported()
            return slot(args[end])
        end
        if head === :block
            value = 0
            for a in args
                a isa LineNumberNode || (value = slot(a))
            end
            return value == 0 ? constant(nothing) : value
        end
        if head === :(=)
            lhs = args[1]
            # `Base.IdSet{NTuple{<:Any,XLA.PJRT.Buffer}}()`
            lhs === :donated_buffers && return locals[lhs] = emit(_donated_buffers, Int[])
            value = slot(args[2])
            lhs isa Symbol && return locals[lhs] = value
            Meta.isexpr(lhs, :ref) || return unsupported()
            return emit(setindex!, [slot(lhs.args[1]); value; Int[slot(a) for a in lhs.args[2:end]]])
        end
        if head === :.
            args[2] isa QuoteNode || return unsupported()                 # a field, not a broadcast
            return emit(getproperty, [slot(args[1]), constant(args[2].value)])
        end
        if _is_execute(x)
            return emit(_execute, [slot(args[2]), slot(args[3]), slot(args[4]), slot(:donated_args_mask), slot(args[6])])
        end
        head in (:call, :ref, :tuple, :curly, :new) || return unsupported()
        a = Int[slot(v) for v in args]
        head === :call && return emit(a[1], a[2:end])
        head === :ref && return emit(getindex, a)
        head === :tuple && return emit(Core.tuple, a)
        head === :new && return emit(_new, a)
        # `:curly`: of constants, so built once
        supported[] && all(in(constants), a) || return emit(Core.apply_type, a)
        return constant(Core.apply_type(Any[values[i] for i in a]...))
    end

    out = slot(body)
    supported[] && return (values, code, out)
    @debug "StableHLOModels: unrecognised call body; the program is called through its thunk"
    return nothing
end

_is_execute(ex::Expr) = ex.head === :call && ex.args[1] == :(XLA.execute_sharded)
_donated_buffers() = Base.IdSet{NTuple{<:Any,Reactant.XLA.PJRT.Buffer}}()

_new(@nospecialize(T), @nospecialize(fields...)) = ccall(:jl_new_structv, Any, 
    (Any, Ptr{Any}, UInt32), T, Any[fields...], length(fields)
)

# `thunk(args...)`, by running its translated body.
function _run_body(program::Tuple, @nospecialize(thunk), @nospecialize(args::Tuple))
    # Other argument types than the program was compiled for: let the thunk raise its own error.
    Tuple{map(Core.Typeof, args)...} == Reactant.Compiler.get_compiled_argtypes(thunk) || return thunk(args...)
    values, code, out = program
    s = copy(values::Vector{Any})
    s[1], s[2] = thunk, args
    GC.@preserve s for (f, a, d) in code::Vector{Tuple{Int,Vector{Int},Int}}
        g, n = s[f], length(a)
        # the common arities spelled out: no argument vector to build
        s[d] = n == 0 ? g() :
               n == 1 ? g(s[a[1]]) :
               n == 2 ? g(s[a[1]], s[a[2]]) :
               n == 3 ? g(s[a[1]], s[a[2]], s[a[3]]) :
               n == 5 ? g(s[a[1]], s[a[2]], s[a[3]], s[a[4]], s[a[5]]) :
               g(Any[s[i] for i in a]...)
    end
    return s[out]
end

_val(::Val{N}) where {N} = N

# `XLA.execute_sharded(exec, device, buffers, donated, Val(n))`. The caller keeps the owners of `buffers` alive.
function _execute(@nospecialize(exec), @nospecialize(device), @nospecialize(buffers::Tuple), mask,
        @nospecialize(nresults::Val))
    PJRT = Reactant.XLA.PJRT
    n = _val(nresults)::Int
    inputs = Ptr{Cvoid}[b for b in buffers]
    donated = UInt8[d for d in mask]
    outputs, futures = Vector{Ptr{Cvoid}}(undef, n), Vector{Ptr{Cvoid}}(undef, n)
    has_futures = Ref{UInt8}(0)
    GC.@preserve exec device begin
        Reactant.MLIR.API.XLAExecuteSharded(
            exec.exec, length(inputs), inputs, device.device, donated, n, outputs, has_futures, futures
        )
    end

    return Any[
        (PJRT.AsyncBuffer(PJRT.Buffer(outputs[i]), has_futures[] != 0 ? PJRT.Future(futures[i]) : nothing),) for i in 1:n
    ]
end

# Inferring it from the thunk would infer the generated call, seconds for a large program. The body names every type it
# builds (`create_result`), so they can be read instead. `nothing` for anything else, and the caller infers.

function _result_type(body::Expr)
    types = Dict{Symbol,Any}()
    _record_types!(types, body)
    return get(types, :result, nothing)
end

function _record_types!(types, @nospecialize(x))
    x isa Expr || return nothing
    if x.head === :block
        foreach(a -> _record_types!(types, a), x.args)
    elseif x.head === :(=) && x.args[1] isa Symbol
        T = _expr_type(types, x.args[2])
        isnothing(T) || (types[x.args[1]] = T)
    end
    return nothing
end

function _expr_type(types, @nospecialize(x))
    x isa Symbol && return get(types, x, nothing)
    x isa QuoteNode && return typeof(x.value)
    x isa Expr || return typeof(x)
    head, args = x.head, x.args
    head === :quote && return typeof(args[1])
    head === :new && return args[1] isa Type ? args[1] : nothing
    head === :block && return isempty(args) ? nothing : _expr_type(types, args[end])
    head === :tuple && return _tuple_type(Any[_expr_type(types, a) for a in args])
    head === :call || return nothing
    f = args[1]
    f isa Type && return f <: Union{Array,AbstractDict} ? f : nothing
    Meta.isexpr(f, :curly) || return nothing
    name, params = f.args[1], f.args[2:end]
    if name === :NamedTuple && length(args) == 2
        names = params[1] isa QuoteNode ? params[1].value : params[1]
        T = _expr_type(types, args[2])
        return names isa Tuple && T !== nothing ? NamedTuple{names,T} : nothing
    end
    name === :ConcretePJRTArray && length(params) == 2 && return Reactant.ConcretePJRTArray{params[1],params[2],1}
    name === :ConcretePJRTNumber && length(params) == 1 && return Reactant.ConcretePJRTNumber{params[1],1}
    
    return nothing
end

_tuple_type(types::Vector{Any}) = any(isnothing, types) ? nothing : Tuple{types...}
