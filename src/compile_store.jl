# A thunk compiled once can be rebuilt in a later process without either:
#
#   tier 1  the XLA executable itself, serialized by the PJRT client, plus the Julia call code Reactant
#           generated for it (`Thunk` = executable + generated body). Skips tracing AND the XLA compile.
#           Only where the client implements `PJRT_Executable_Serialize` (CPU does; the jax-mps Metal plugin
#           answers "UNIMPLEMENTED").
#   tier 2  the traced module as MLIR text (`serializable = true` keeps it), recompiled by XLA on load.
#           Skips tracing and the MLIR passes; works on every backend.
#
# What it does NOT remove: the small per-shape programs Reactant compiles on its own when host code
# touches device arrays (a model's first forward at a new size spends ~10 s on four of them). They do not
# pass through here.
#
# Soundness is the point of the design. A wrong hit is not a slow run, it is a SILENT wrong answer, so the
# key is conservative and anything it cannot describe is not stored (a normal compile happens instead):
#
#   * every argument is described by value, down to the fields of the layer structs (Lux layers hold their
#     hyperparameters as values, not types), and arrays that are baked into the program as constants (plain
#     host arrays) by their contents. Reactant device arrays are traced as parameters, so shape and type
#     are enough for them.
#   * a type from `Main`, from a module inside it (a script or REPL `module`), or from any other module that is
#     not a loaded package makes the call unkeyable: its code is not under any build id.
#   * the build id of EVERY loaded package is in the key, so changing the code of any package (a layer's
#     forward method, Reactant, this package) is a miss. The same rule as the JIT cache of `model_cache.jl`.
#     A package loaded by `include` has no build id and makes everything unkeyable.
#     NOT covered: edits that Revise applies to a loaded package leave its build id unchanged.
#   * the hardware: the platform, ordinal and model of the device the arguments are on, and the host CPU with
#     its features (executables are native code, and a depot may be shared by unlike machines).
#   * Julia and Reactant_jll versions, the `CompileOptions`, and anything extra a package registers with
#     `register_compile_store_key!` (global state the trace reads, such as a selected attention kernel).
#
# Opt in with `enable_compile_store!()` or `STABLEHLOMODELS_COMPILE_STORE=<dir>`. It never deletes anything
# on its own; `clear_compile_store!` does.

using SHA: SHA

const MLIR = Reactant.MLIR     # the `@dispose` macro below is looked up by this name
const Libdl = Reactant.Libdl

const COMPILE_STORE = Ref{Union{Nothing,String}}(nothing)
const COMPILE_STORE_HOOKS = Function[]
const COMPILE_STORE_STATS = Dict{Symbol,Int}(:hit => 0, :miss => 0, :skipped => 0, :failed => 0)

"""
    enable_compile_store!(dir = joinpath(model_cache_dir(), "compiled")) -> String

Turn on the on-disk store of compiled programs: from now on every entry a `CompiledHLOModule` or
`CompiledHLOStack` compiles is looked up in `dir` first and saved there after a miss, so building the same
model for the same shapes in a later session skips tracing (and, where the backend can serialize
executables, the XLA compile too). See the notes at the top of `compile_store.jl` for what is and is not
covered, and why a hit is trustworthy.

!!! warning "Revise"
    Code that Revise changes in a running session keeps its package's build id, so the store would return
    the program compiled from the old code. Do not enable the store while editing a model's code with Revise.

Also enabled by `STABLEHLOMODELS_COMPILE_STORE=<dir>` in the environment.
"""
function enable_compile_store!(dir::AbstractString=joinpath(model_cache_dir(), "compiled"))
    COMPILE_STORE[] = mkpath(abspath(dir))
    return COMPILE_STORE[]
end

"""
    disable_compile_store!()

Stop using the store for this session. Files stay on disk.
"""
disable_compile_store!() = (COMPILE_STORE[] = nothing; nothing)

"""
    compile_store_dir() -> Union{Nothing,String}

The store directory, or `nothing` when the store is disabled.
"""
compile_store_dir() = COMPILE_STORE[]

"""
    compile_store_stats() -> NamedTuple

This session's counts of `hit`s, `miss`es (compiled and saved), `skipped` calls (not keyable, compiled
normally) and `failed` loads (fell back to compiling).
"""
compile_store_stats() = (; hit=COMPILE_STORE_STATS[:hit], miss=COMPILE_STORE_STATS[:miss],
    skipped=COMPILE_STORE_STATS[:skipped], failed=COMPILE_STORE_STATS[:failed])

"""
    clear_compile_store!(dir = compile_store_dir())

Delete every stored program under `dir`, including leftovers of interrupted saves. Anything else in `dir`
is left alone.
"""
function clear_compile_store!(dir::Union{Nothing,AbstractString}=COMPILE_STORE[])
    isnothing(dir) && throw(ArgumentError("no compile store is enabled; pass a directory"))
    isdir(dir) || return nothing
    for name in readdir(dir)
        # `<key>` or, from `_save_thunk`, `<key>.tmp<pid>-<time>`
        m = match(r"^[0-9a-f]{64}(\.tmp\d+-\d+)?$", name)
        path = joinpath(dir, name)
        !isnothing(m) && isdir(path) && (!isnothing(m[1]) || isfile(joinpath(path, "meta.jls"))) &&
            rm(path; force=true, recursive=true)
    end
    return nothing
end

"""
    register_compile_store_key!(f::Function)

Add `f() -> String` to the key of every stored program. For global state the trace reads that is not in
the arguments: a model package registers, say, the selected attention kernel and its calibration.
"""
register_compile_store_key!(f::Function) = (push!(COMPILE_STORE_HOOKS, f); nothing)

function _init_compile_store()
    dir = get(ENV, "STABLEHLOMODELS_COMPILE_STORE", "")
    isempty(dir) || (COMPILE_STORE[] = mkpath(abspath(dir)))
    return nothing
end

struct _Unkeyable <: Exception
    why::String
end

# A type, and every type among its parameters, must come from Julia itself or from a loaded package.
function _check_module(T::DataType)
    root = Base.moduleroot(parentmodule(T))
    root === Base || root === Core || (root !== Main && nameof(root) !== :StableHLOModelsCache &&
        get(Base.loaded_modules, Base.PkgId(root), nothing) === root && Base.module_build_id(root) != 0) ||
        throw(_Unkeyable("$(T) is not defined in a loaded package, so no build id covers its code"))
    foreach(p -> p isa Type && _check_module(p), T.parameters)
    
    return nothing
end
_check_module(T::UnionAll) = _check_module(Base.unwrap_unionall(T))
_check_module(T::Union) = (_check_module(T.a); _check_module(T.b))
_check_module(::Core.TypeofBottom) = nothing

# Type names as in no particular scope: by default they are qualified or not by what `Main` has imported.
_qualified(x) = sprint(print, x; context=:module => nothing)

# Whether `x` is a view, reshape, … of a device array: reading its contents to hash them is not possible.
_wraps_device_array(x::AbstractArray) =
    (p = parent(x); p !== x && (p isa Reactant.AbstractConcreteArray || _wraps_device_array(p)))

# Canonical text for everything a trace can depend on. Writes to `io`; throws `_Unkeyable`.
function _describe!(io::IO, x, depth::Int=0)
    depth > 40 && throw(_Unkeyable("nesting deeper than 40 levels"))
    if x isa Reactant.AbstractConcreteArray || x isa Reactant.AbstractConcreteNumber
        device = Reactant.XLA.device(x)
        isnothing(device) && throw(_Unkeyable("a sharded array in the arguments"))
        push!(get(io, :devices, Any[]), device)    # collected for `_store_key`
        print(io, "R:", typeof(x), size(x), ';')
    elseif x isa AbstractArray && _wraps_device_array(x)
        throw(_Unkeyable("a wrapped device array ($(nameof(typeof(x)))) in the arguments"))
    elseif x isa AbstractArray
        # A plain host array in the arguments is traced as a CONSTANT: its contents are part of the program.
        eltype(x) <: Number || throw(_Unkeyable("array of $(eltype(x)) in the arguments"))
        print(io, "A:", typeof(x), size(x), ':')
        write(io, SHA.sha256(reinterpret(UInt8, vec(collect(x)))))
        print(io, ';')
    elseif x isa Union{Number,Symbol,AbstractString,Nothing,Missing}
        print(io, typeof(x), '=', repr(x; context=io), ';')
    elseif x isa Type
        _check_module(x)
        print(io, "T:", x, ';')
    elseif x isa Tuple || x isa NamedTuple
        print(io, typeof(x), '(')
        foreach(v -> _describe!(io, v, depth + 1), x)
        print(io, ')')
    elseif x isa Function && Base.issingletontype(typeof(x))
        _check_module(typeof(x))
        print(io, "F:", typeof(x), ';')
    elseif isstructtype(typeof(x)) && !(x isa Module) && !(x isa Ptr) && !(x isa Dict) && !(x isa Task)
        _check_module(typeof(x))
        print(io, typeof(x), '{')
        for i in 1:nfields(x)
            isdefined(x, i) || throw(_Unkeyable("undefined field in $(typeof(x))"))
            _describe!(io, getfield(x, i), depth + 1)
        end
        print(io, '}')
    else
        throw(_Unkeyable("cannot describe a $(typeof(x))"))
    end

    return nothing
end

# The build id of every loaded package. `nothing` when one has none (loaded by `include`, so nothing says
# when its code changes).
function _code_fingerprint()
    ids = Pair{String,UInt128}[]
    for (pkg, m) in Base.loaded_modules
        (m === Base || m === Core || m === Main) && continue   # other uuid-less modules do count
        pkg.name == "StableHLOModelsCache" && continue    # the JIT cache is a loading detail, not code
        id = Base.module_build_id(m)
        id == 0 && return nothing
        push!(ids, pkg.name => id)
    end
    return sort!(ids)
end

const _HOST_CPU = Ref("")

# The host CPU as LLVM detects it, name and feature flags: what native code may be built for.
function _host_cpu()
    isempty(_HOST_CPU[]) || return _HOST_CPU[]
    llvm = Libdl.dlopen(Base.libllvm_path())
    function query(name)
        p = ccall(Libdl.dlsym(llvm, name), Cstring, ())
        s = unsafe_string(p)
        ccall(Libdl.dlsym(llvm, :LLVMDisposeMessage), Cvoid, (Cstring,), p)
        return s
    end
    return _HOST_CPU[] = string(query(:LLVMGetHostCPUName), ' ', query(:LLVMGetHostCPUFeatures))
end

# `(key, device)`: `device` is the one Reactant compiles these arguments for.
function _store_key(f, args, compile_options)
    XLA = Reactant.XLA
    buf = IOBuffer()
    devices = Any[]
    # fully qualified type names, as in `_qualified`
    io = IOContext(buf, :module => nothing, :devices => devices)
    fp = _code_fingerprint()
    isnothing(fp) && throw(_Unkeyable("a loaded package has no build id (loaded with `include`?)"))
    print(io, "v2;", VERSION, ';', pkgversion(Reactant), ';', pkgversion(Reactant.Reactant_jll), ';',
        _host_cpu(), ';', repr(compile_options; context=io), ';', f, ';')
    for (n, id) in fp
        print(io, n, '=', id, ',')
    end
    for h in COMPILE_STORE_HOOKS
        print(io, "hook:", h(), ';')
    end
    _check_module(typeof(f))
    foreach(a -> _describe!(io, a), args)
    # As Reactant chooses: the device the arguments are on, else the default client's default device.
    allequal(devices) || throw(_Unkeyable("arguments on more than one device"))
    device = isempty(devices) ? XLA.default_device(XLA.default_backend()) : first(devices)
    client = XLA.client(device)
    XLA.runtime(client) isa Val{:PJRT} || throw(_Unkeyable("not a PJRT client"))
    print(io, "device:", XLA.platform_name(client), ':', XLA.device_ordinal(device), ':', XLA.device_kind(device))
    
    return bytes2hex(SHA.sha256(take!(buf))), device
end

# ── compile, through the store ──────────────────────────────────────────────────────────────────

# Set by the KernelDispatch extension (`ext/StableHLOModelsKernelDispatchExt.jl`) to `KernelDispatch.compile_traced`,
# the function behind `KernelDispatch.@compile`: it compiles what `Reactant.@compile` compiles, and also a program
# whose gradient runs through a KernelDispatch kernel op (each kernel call differentiated by the op's own
# `backward`), which `Reactant.@compile` refuses. Without KernelDispatch loaded it stays `nothing`.
const TRACED_COMPILE = Ref{Any}(nothing)

# What `@compile compile_options = o f(args...)` does, as a function, optionally keeping the traced module.
# With KernelDispatch loaded it is `KernelDispatch.@compile compile_options = o f(args...)`.
function _plain_compile(f, args, compile_options; serializable::Bool=false)
    hook = TRACED_COMPILE[]
    isnothing(hook) || return Base.invokelatest(hook, f, args...; compile_options, serializable)
    return @compile compile_options = compile_options serializable = serializable f(args...)
end

"""
    CompiledProgram{R}

A compiled program (a Reactant `Thunk`) behind a type that is the same in every session, called without compiling
anything for that program.

A `Thunk`'s type carries a tag unique to the compile that made it (`:var"##_fwd_fn_reactant#2290"`), because
Reactant's generated call looks the program's body up by that tag. Stored with that type, the tag leaked into
`CompiledHLOModule`, `CompiledHLOStack`, `CompiledHLOModel` and every function specialised on them — a model's
host glue (recycling loops, samplers, backward walks) — so the JIT cache ([`precompile_models`](@ref)) could
never hold that code. So the thunk is held as `Any`, and its return type `R` is a type parameter, asserted at the
call: everything downstream stays type-stable, and `R` is made of device-array and NamedTuple types, which carry
no tag.

The thunk's own generated call cannot be cached either, and for a large program (a diffusion module) compiling it
takes tens of seconds. So `call` runs the same body as a list of calls translated from it (`thunk_call.jl`), by
ordinary code that is compiled once. `call` is `nothing` where that is not possible (a sharded program, an unknown
backend, a body with an unrecognised form), and the thunk is then called as usual. `GENERIC_CALL[] = false` does that
for every program.

`R` is read off the body; only when it cannot be is it inferred from the thunk, which costs build time.
"""
struct CompiledProgram{R}
    thunk::Any
    call::Any       # `call(thunk, args)`, or `nothing`: `thunk(args...)`
end

# Off: every program is called through its thunk. For comparing the two paths.
const GENERIC_CALL = Ref(true)

# Set by the KernelDispatch extension: `(program) -> (call, R)` for a compiled program that is not a `Thunk`.
const OTHER_PROGRAMS = Ref{Any}(nothing)

function (t::CompiledProgram{R})(args...) where {R}
    (isnothing(t.call) || !GENERIC_CALL[]) && return t.thunk(args...)::R
    return t.call(t.thunk, args)::R
end

# `(call, R)` for `CompiledProgram`; each `nothing` where it is not available.
function _generic_program(@nospecialize(thunk))
    if !(thunk isa Reactant.Compiler.Thunk)
        hook = OTHER_PROGRAMS[]
        return isnothing(hook) ? (nothing, nothing) : Base.invokelatest(hook, thunk)
    end
    body = _call_body(thunk)
    program = isnothing(body) ? nothing : _translate(body)
    isnothing(program) && return (nothing, nothing)
    return (_thunk_call(program), _result_type(body))
end

# `@nospecialize`: the thunk's type carries the tag, so a specialisation on it would be compiled again for every program.
_thunk_call(program::Tuple) = (@nospecialize(thunk), @nospecialize(args)) -> _run_body(program, thunk, args)

# `args` are the arguments the thunk was compiled for: it accepts exactly their types, so the return type found
# for them is the one every call returns.
function _erase(@nospecialize(thunk), args)
    call, R = _generic_program(thunk)
    isnothing(R) && (R = Core.Compiler.return_type(thunk, Tuple{map(Core.Typeof, args)...}))
    return CompiledProgram{R}(thunk, call)
end

"""
    _compile(f, args...; compile_options) -> CompiledProgram

[`_compile_thunk`](@ref), its thunk wrapped as a [`CompiledProgram`](@ref).
"""
_compile(f, args...; compile_options=Reactant.CompileOptions()) =
    _erase(_compile_thunk(f, args...; compile_options), args)

"""
    _compile_thunk(f, args...; compile_options)

`@compile compile_options = compile_options f(args...)`, going through the on-disk store when it is enabled.
"""
function _compile_thunk(f, args...; compile_options=Reactant.CompileOptions())
    store = COMPILE_STORE[]
    # Never while precompiling: a JIT-cache workload must really trace, or the cache would not hold the
    # code that tracing runs (`precompile_models` builds its cache in exactly such a process).
    (isnothing(store) || Base.generating_output()) && return _plain_compile(f, args, compile_options)
    key, device = try
        _store_key(f, args, compile_options)
    catch e
        e isa _Unkeyable || rethrow()
        COMPILE_STORE_STATS[:skipped] += 1
        @debug "StableHLOModels compile store: not stored" reason = e.why
        return _plain_compile(f, args, compile_options)
    end
    dir = joinpath(store, key)
    if isfile(joinpath(dir, "meta.jls"))
        th = try
            _load_thunk(dir, f, args, compile_options, device)
        catch e
            COMPILE_STORE_STATS[:failed] += 1
            @warn "StableHLOModels compile store: could not load a stored program; compiling instead." dir exception = e
            nothing
        end
        if !isnothing(th)
            COMPILE_STORE_STATS[:hit] += 1
            return th
        end
    end
    stale = isdir(dir)      # an entry that is there but was not used: damaged or rejected
    th = _plain_compile(f, args, compile_options; serializable=true)
    COMPILE_STORE_STATS[:miss] += 1
    try
        stale && rm(dir; force=true, recursive=true)
        _save_thunk(dir, th)
    catch e
        @warn "StableHLOModels compile store: could not save the compiled program." dir exception = e
    end
    return th
end

# The executable's own bytes, or empty when the client cannot serialize.
function _serialize_executable(exec)
    sz = Ref{Csize_t}(0)
    ptr = try
        Reactant.MLIR.API.PjRtLoadedExecutableSerialize(exec.exec, sz)
    catch
        C_NULL
    end
    ptr == C_NULL && return UInt8[]
    return copy(unsafe_wrap(Array, ptr, Int(sz[])))
end

function _save_thunk(dir::AbstractString, th)
    # A kernel-differentiating program (`KernelDispatch.compile_autodiff`) is two compiles behind its own callable,
    # not one Reactant `Thunk`: it is not stored.
    th isa Reactant.Compiler.Thunk || return false
    ex = th.exec
    (ex isa Reactant.XLA.PJRT.LoadedExecutable && !ex.is_sharded && ex.num_replicas == 1 &&
     ex.num_partitions == 1 && !isnothing(th.device)) || return false
    isempty(th.module_string) && return false
    C = Reactant.Compiler
    meta = (; body=C.__thunk_fwd_body_cache[C.get_tag(th)], isclosure=C.get_isclosure(th),
        nouts=ex.num_outputs, nparams=ex.num_parameters, donated=th.donated_args_mask,
        gdids=th.global_device_ids, sync=th.compiled_with_sync, argtys=_qualified(C.get_compiled_argtypes(th)))
    tmp = string(dir, ".tmp", getpid(), "-", time_ns())
    mkpath(tmp)
    try
        Serialization.serialize(joinpath(tmp, "meta.jls"), meta)
        write(joinpath(tmp, "exec.bin"), _serialize_executable(ex))
        write(joinpath(tmp, "module.mlir"), th.module_string)
        isdir(dir) || mv(tmp, dir)      # a concurrent writer of the same key produced the same program
    finally
        rm(tmp; force=true, recursive=true)
    end
    return true
end

function _xla_compile_options(compile_options, ordinal::Int)
    XLA = Reactant.XLA
    return XLA.make_compile_options(; device_id=Int64(ordinal),
        xla_compile_options=compile_options.xla_compile_options, num_replicas=1, num_partitions=1,
        xla_debug_options=compile_options.xla_debug_options,
        xla_executable_build_options=merge((; use_shardy_partitioner=false, use_spmd_partitioning=false),
            compile_options.xla_executable_build_options)
        )
end

function _load_thunk(dir::AbstractString, f, args, compile_options, device)
    XLA = Reactant.XLA
    meta = Serialization.deserialize(joinpath(dir, "meta.jls"))
    argtys = Tuple{map(Core.Typeof, args)...}
    _qualified(argtys) == meta.argtys || return nothing
    client = XLA.client(device)
    proto = _xla_compile_options(compile_options, Int(XLA.device_ordinal(device)))
    str = read(joinpath(dir, "module.mlir"), String)
    exec = nothing
    bytes = read(joinpath(dir, "exec.bin"))
    if !isempty(bytes)                                              # tier 1: no trace, no XLA compile
        pb = Reactant.ProtoUtils.proto_to_bytes(proto)
        ptr = GC.@preserve bytes pb MLIR.API.PjRtClientLoadSerializedExecutable(
            client.client, pointer(bytes), length(bytes), pointer(pb), length(pb))
        ptr == C_NULL || (exec = XLA.PJRT.LoadedExecutable(ptr, meta.nouts, meta.nparams, false, 1, 1))
    end
    if isnothing(exec)                                             # tier 2: no trace, XLA compiles
        exec = MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
            MLIR.IR.activate(ctx)
            try
                mod = parse(MLIR.IR.Module, str)
                try
                    XLA.compile(client, mod; compile_options=proto, num_outputs=meta.nouts,
                        num_parameters=meta.nparams, is_sharded=false, num_replicas=1, num_partitions=1)
                finally
                    MLIR.IR.dispose(mod)
                end
            finally
                MLIR.IR.deactivate(ctx)
            end
        end
    end
    return Reactant.Compiler.register_thunk(
        f, argtys, meta.body, meta.isclosure, exec, device, str, client, meta.gdids, meta.donated, 
        meta.sync
    )
end
