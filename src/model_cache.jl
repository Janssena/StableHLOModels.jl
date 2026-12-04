# Building a `CompiledHLOModule` / `CompiledHLOStack` spends most of its time in Julia compiling the
# code Reactant and Enzyme run to trace it, and every new process pays that again (about 24 s for one
# imported transformer block, minutes for a large Julia-defined model). `precompile_models` builds a
# cache of that JIT ONCE, explicitly, for one environment; every later session in that environment
# loads it automatically.
#
# Why per environment, and why a generated package. Julia discards cached native code as soon as a
# package loaded LATER adds a method that code could dispatch to, and the Reactant tracer is
# invalidated by very ordinary packages (anything that adds `broadcasted` methods). So a cache is only
# reliable if it was compiled with exactly the packages the session loads. `precompile_models`
# therefore writes a small package, `StableHLOModelsCache`, that depends on EVERY direct dependency
# of the environment and runs the model workloads during its own precompilation, in a subprocess.
#
# Why a function and not a `Pkg.precompile` step: a build takes minutes per model, needs a working
# Reactant device, and must not fail `Pkg.precompile` for the whole environment on a machine without
# one (a login node, CI). It is also something to run on a particular node of a cluster.
#
# The cache is never rebuilt implicitly. When any package in the environment changes it is reported
# as out of date and simply not used.
#
# This is a port of BioFoldPrecompile.jl, generalised: the workload extension point lives here (a
# model package adds its method from its ordinary StableHLOModels extension), and a user without a
# model package, for instance one importing PyTorch or JAX models, passes a `script`.

const CACHE_NAME = "StableHLOModelsCache"
# Namespace for the per-environment cache UUIDs: uuid5(NAMESPACE, abspath(project)).
const CACHE_NAMESPACE = UUID("3b1d1b5e-6c0e-4f7e-9a53-0d6a3e5d2f41")
const SELF_UUID = UUID("691f9762-efaa-4c6c-86fd-41d11cf9680e")
const PRECOMPILETOOLS_UUID = UUID("aea7be01-6a6a-4083-8856-8a6e6704d82a")

"""
    precompile_workload(::StaticSymbol{name}; backward::Bool[, precision::Type])

Build and run one model once, so its Julia JIT is cached by [`precompile_models`](@ref). One method per
model symbol, defined by the MODEL package in its ordinary StableHLOModels extension; this package
knows no models. See [`available_models`](@ref).

A workload should build the compiled model on a tiny input produced by the real featurizer (the cache
is keyed on types, not sizes), run `forward` once and, when `backward`, the gradient once.

`precision` (the floating-point type the model is compiled in) is passed only for a precision other
than `Float32`, and only to a model that declares it with [`supports_precision`](@ref): the traced
code is specialised on the element type, so each precision is its own workload.

```julia
StableHLOModels.precompile_workload(::StaticSymbol{:mymodel}; backward::Bool) = ...
```

Public, not exported.
"""
function precompile_workload end

"""
    supports_precision(::StaticSymbol{name}, ::Type) -> Bool

Whether model `name`'s workload can build in that precision: `Float32` only, unless the model package
adds a method. Public, not exported.
"""
supports_precision(::StaticSymbol, ::Type) = false
supports_precision(::StaticSymbol, ::Type{Float32}) = true

"""
    available_models() -> Vector{Symbol}

The model symbols that have a [`precompile_workload`](@ref) method in this session. Public, not exported.
"""
function available_models()
    syms = Symbol[]
    for m in methods(precompile_workload)
        sig = Base.unwrap_unionall(m.sig)
        length(sig.parameters) == 2 || continue
        S = sig.parameters[2]
        S isa DataType && S <: StaticSymbol && length(S.parameters) == 1 &&
            S.parameters[1] isa Symbol && push!(syms, S.parameters[1])
    end
    return sort!(unique!(syms))
end

# Called from the generated package's `@compile_workload`. No models and no script means every model
# available in the environment. Validates the whole selection first, so an unknown symbol fails in
# seconds rather than after the first model's multi-minute workload.
function _run_workloads(models::Tuple{Vararg{Symbol}}; backward::Bool,
    precisions::Tuple{Vararg{Type}}=(Float32,), script::Bool=false)

    avail = available_models()
    sel = isempty(models) && !script ? Tuple(avail) : models
    isempty(sel) && !script && error("StableHLOModels: nothing to warm up. A model package provides " *
        "workloads (see `precompile_workload`); otherwise pass `script = \"warmup.jl\"` to " *
        "`precompile_models`."
    )
    missing_ = [m for m in sel if !(m in avail)]
    isempty(missing_) || error(
        "StableHLOModels: no workload for $(missing_). Available in this environment: $(avail)."
    )
    for m in sel, T in precisions
        if !supports_precision(static(m), T)
            println(stderr, "[StableHLOModels] ", m, ": no ", T, " workload, skipped")
            continue
        end
        # Float32 without the keyword, so a model package whose workload predates `precision` works.
        t = @elapsed (T === Float32 ? 
            precompile_workload(static(m); backward) :
            precompile_workload(static(m); backward, precision=T)
        )
        println(stderr, "[StableHLOModels] ", m, " (", T, ") workload: ", round(t; digits=1), " s")
    end
    return collect(sel)
end

"""
    model_cache_dir() -> String

Root directory of all environments' caches: `STABLEHLOMODELS_CACHE_DIR`, else
`<first depot>/stablehlomodels/model_cache`. Public, not exported.
"""
model_cache_dir() = get(ENV, "STABLEHLOMODELS_CACHE_DIR",
    joinpath(first(DEPOT_PATH), "stablehlomodels", "model_cache")
)

_cache_uuid(project::AbstractString) = uuid5(CACHE_NAMESPACE, abspath(project))
_cache_root(project::AbstractString) = joinpath(model_cache_dir(), string(_cache_uuid(project)))
_cache_pkgid(project::AbstractString) = Base.PkgId(_cache_uuid(project), CACHE_NAME)
_cache_info_path(project::AbstractString) = joinpath(_cache_root(project), "cache.toml")

function _manifest_path(project::AbstractString)
    dir = dirname(project)
    for name in ("Manifest-v$(VERSION.major).$(VERSION.minor).toml", "Manifest.toml", "JuliaManifest.toml")
        f = joinpath(dir, name)
        isfile(f) && return f
    end
    return nothing
end

const BUILD_ENV_HOOKS = Function[]

"""
    register_build_env!(f)

Register `f() -> AbstractDict{String,String}` to supply environment variables for the subprocess that
[`precompile_models`](@ref) builds the cache in. For a package whose workloads depend on a SESSION
setting that a fresh process would not see, such as a data directory chosen with a setter function
rather than an environment variable. Hooks run at the start of each build; `precompile_models`' own
`env` keyword takes precedence over them. Registering the same function twice has no effect.
Public, not exported.
"""
register_build_env!(f) = (f in BUILD_ENV_HOOKS || push!(BUILD_ENV_HOOKS, f); nothing)

"""
    precompile_models(models::Symbol...; 
        script = nothing, backward = true, precisions = (Float32,), cpu_target = nothing, 
        project = Base.active_project(), env = Dict()
    )

Build (or rebuild) the JIT cache for the environment `project`. This is the only function that ever
builds: it takes minutes per model, and is meant to be run explicitly, once, for example on the
login node before submitting jobs. Every later session in `project` loads the cache automatically,
until any package in the environment changes; then it is reported as out of date and not used, and
not rebuilt until you call this again.

What gets built is the union of
- the workloads of `models` (symbols whose [`StableHLOModels.precompile_workload`](@ref) method a model
  package provides; see [`StableHLOModels.available_models`](@ref)), or every available model when
  neither `models` nor `script` is given, and
- the `script`, if given: a file that builds and runs YOUR model once on a tiny input, the way a real
  session would. It is `include`d inside the cache package, so it may `using` any direct dependency of
  the environment, and sees the globals `BACKWARD::Bool` and `PRECISIONS::Tuple`. Use this for models
  imported from PyTorch or JAX, for which no model package exists.

# Keyword Arguments
- `script`: path to the warm-up script described above. (default: `nothing`)
- `backward`: also compile the gradient path. (default: `true`)
- `precisions`: floating-point types to build each named model for. A Float32 cache does little for a
  Float16 model, because the traced code is specialised on the element type. Models that do not
  support a precision skip it. (default: `(Float32,)`)
- `cpu_target`: `JULIA_CPU_TARGET` for the cache image. Dependencies keep the target of their existing
  images, so for another CPU prefer exporting `JULIA_CPU_TARGET` for the whole depot. The building
  session does not load a `cpu_target` cache; new sessions do. (default: `nothing`, the session's own)
- `project`: the environment to build for. (default: the active project)
- `env`: extra environment variables for the build subprocess, for a model package whose workload
  reads configuration from the environment. (default: none)

Replaces any existing cache for `project`. Returns the models that were built.

`STABLEHLOMODELS_CACHE=off` disables loading, and `STABLEHLOMODELS_CACHE_DIR` moves the caches.
"""
function precompile_models(models::Symbol...; script::Union{Nothing,AbstractString}=nothing,
    backward::Bool=true, precisions::Tuple{Vararg{Type}}=(Float32,),
    cpu_target::Union{Nothing,AbstractString}=nothing,
    project::Union{Nothing,AbstractString}=Base.active_project(),
    env::AbstractDict=Dict{String,String}())

    # `Tuple{Vararg{Type{<:AbstractFloat}}}` would reject `(Float32,)`: its type is `Tuple{DataType}`.
    all(T -> T <: AbstractFloat, precisions) || throw(ArgumentError(
        "`precisions` must be floating-point types, got $(precisions)."))
    isnothing(script) || isfile(script) || throw(ArgumentError("script not found: $script"))
    isnothing(project) && error("StableHLOModels: no active project; activate an environment first.")
    project = abspath(project)
    isfile(project) || error("StableHLOModels: project file not found: $project")

    proj = TOML.parsefile(project)
    deps = Dict{String,String}(get(proj, "deps", Dict{String,Any}()))
    # The project itself when it is a package (e.g. developing a package that uses this one).
    haskey(proj, "name") && haskey(proj, "uuid") && (deps[proj["name"]] = proj["uuid"])
    deps["StableHLOModels"] = string(SELF_UUID)
    deps["PrecompileTools"] = string(PRECOMPILETOOLS_UUID)

    manifest = _manifest_path(project)
    isnothing(manifest) && error("StableHLOModels: $project has no Manifest; instantiate it first.")
    
    occursin(string(SELF_UUID), read(manifest, String)) || error(
        "StableHLOModels: StableHLOModels is not in $(manifest). Add it to this environment " *
        "(`Pkg.add` / `Pkg.develop`) before building its cache."
    )

    root = _cache_root(project)
    rm(root; force=true, recursive=true)
    _write_cache_package(root, _cache_uuid(project), deps, models, backward, precisions, script)

    code = """
        push!(LOAD_PATH, $(repr(root)))
        m = Base.require(Base.PkgId(Base.UUID($(repr(string(_cache_uuid(project))))), $(repr(CACHE_NAME))))
        println("[StableHLOModels] MODELS_BUILT ", join(m.MODELS_BUILT[], ","))
        """
    # The build session loads StableHLOModels, whose hook would otherwise try to load the (stale)
    # cache we are rebuilding.
    subenv = Dict{String,String}()
    for hook in BUILD_ENV_HOOKS, (k, v) in Base.invokelatest(hook)
        subenv[string(k)] = string(v)
    end
    for (k, v) in env
        subenv[string(k)] = string(v)
    end
    subenv["STABLEHLOMODELS_CACHE"] = "off"
    isnothing(cpu_target) || (subenv["JULIA_CPU_TARGET"] = cpu_target)
    cmd = addenv(`$(Base.julia_cmd()) --project=$(project) -e $code`, subenv)

    @info "StableHLOModels: building the JIT cache for $(project). This takes minutes per model."
    lines = String[]
    t = @elapsed begin
        # Stream the build's output (it can run for many minutes) while keeping it for parsing.
        proc = open(pipeline(ignorestatus(cmd); stderr=stderr), "r")
        for l in eachline(proc)
            println(l)
            push!(lines, l)
        end
        wait(proc)
        success(proc) || (rm(root; force=true, recursive=true);
            error("StableHLOModels: the cache build failed (see output above).")
        )
    end
    m = match(r"\[StableHLOModels\] MODELS_BUILT (\S*)", join(lines, "\n"))
    built = isnothing(m) ? Symbol[] : Symbol.(filter(!isempty, split(m[1], ',')))

    open(_cache_info_path(project), "w") do io
        TOML.print(io, Dict(
            "project" => project, "models" => string.(built), "backward" => backward,
            "script" => isnothing(script) ? "" : abspath(script),
            "precisions" => string.(collect(precisions)),
            "julia" => string(VERSION), "flags" => string(Base.CacheFlags()),
            "cpu_target" => something(cpu_target, get(ENV, "JULIA_CPU_TARGET", "native")),
            "build_seconds" => round(t; digits=1))
        )
    end
    if isnothing(cpu_target)
        @info "StableHLOModels: built the JIT cache in $(round(t / 60; digits=1)) min. Sessions in " *
              "this environment now load it automatically."
        # Only this session's own environment can use it here; for another one, a load would just
        # report the cache as out of date, because this session's packages are not that environment's.
        project == abspath(something(Base.active_project(), "")) && load_cache(; project)
    else
        # The build recompiled the dependencies for `cpu_target` too, and the cache is linked to
        # those images, while this session already runs the native ones: it cannot load the
        # cache, but new sessions pick up the consistent set.
        @info "StableHLOModels: built the JIT cache for cpu_target = $(repr(cpu_target)) in " *
              "$(round(t / 60; digits=1)) min. New sessions in this environment load it " *
              "automatically (not this one)."
    end
    return built
end

function _write_cache_package(root, uuid, deps, models, backward, precisions=(Float32,),
    script::Union{Nothing,AbstractString}=nothing)

    pkgdir = joinpath(root, CACHE_NAME)
    mkpath(joinpath(pkgdir, "src"))
    open(joinpath(pkgdir, "Project.toml"), "w") do io
        TOML.print(io, Dict(
            "name" => CACHE_NAME, "uuid" => string(uuid), "version" => "0.1.0", "deps" => deps)
        )
    end
    src = IOBuffer()
    println(src, """
        # Generated by StableHLOModels.precompile_models — do not edit; rebuilt on every call.
        #
        # Depends on every direct dependency of the environment it was built for, so the code its
        # workload compiles was compiled against every method that environment can load.
        module $CACHE_NAME
        """)
    for d in sort!(collect(keys(deps)))
        println(src, "import ", d)
    end
    println(src, """

        # Unique per build: makes every existing image of this package stale, so a rebuild is never
        # skipped because Julia finds an older image it considers valid (e.g. one built for
        # another CPU target that this CPU can also run).
        const BUILD_ID = $(repr(string(time_ns())))
        const MODELS_REQUESTED = $(repr(Tuple(models)))
        const BACKWARD = $backward
        const PRECISIONS = ($(join(string.(precisions), ", ")),)
        const MODELS_BUILT = Ref{Vector{Symbol}}(Symbol[])

        PrecompileTools.@setup_workload begin
            PrecompileTools.@compile_workload begin
                MODELS_BUILT[] = StableHLOModels._run_workloads(MODELS_REQUESTED; backward=BACKWARD,
                    precisions=PRECISIONS, script=$(!isnothing(script)))
        $(isnothing(script) ? "" : "        include($(repr(abspath(script))))")
            end
        end

        end # module""")
    write(joinpath(pkgdir, "src", "$CACHE_NAME.jl"), String(take!(src)))
    return pkgdir
end

"""
    load_cache(; project = Base.active_project()) -> Union{Module,Nothing}

Load the JIT cache for `project` if one exists and is valid for this session (same packages, Julia
version, compatible flags and CPU). Never builds: an out-of-date cache is reported once and skipped.
Called automatically once `StableHLOModels` has finished loading. Public, not exported.

Loading the cache loads every direct dependency of the environment, since the cache depends on all of
them. Set `STABLEHLOMODELS_CACHE=off` for a session that should not.
"""
function load_cache(; project::Union{Nothing,AbstractString}=Base.active_project())
    Base.generating_output() && return nothing
    get(ENV, "STABLEHLOMODELS_CACHE", "") == "off" && return nothing
    isnothing(project) && return nothing
    project = abspath(project)
    isfile(_cache_info_path(project)) || return nothing
    pkg = _cache_pkgid(project)
    Base.root_module_exists(pkg) && return Base.root_module(pkg)
    root = _cache_root(project)
    # This usually runs inside a `using` (from a package callback), and `using` caches load-path
    # lookups for its whole duration (`Base.LOADING_CACHE`), so a load-path entry added now would be
    # invisible to the `require` below ("Cannot locate source"). Suspend that cache while locating and
    # loading the cache package, then hand it back to the outer `using`.
    outer_cache = Base.LOADING_CACHE[]
    Base.LOADING_CACHE[] = nothing
    try
        root in LOAD_PATH || push!(LOAD_PATH, root)
        if Base.isprecompiled(pkg)
            return Base.require(pkg)
        end
        filter!(!=(root), LOAD_PATH)
        @info "StableHLOModels: the JIT cache for this environment is out of date (a package " *
              "changed) or was built for other Julia flags, so it is not used. Rebuild it with " *
              "`StableHLOModels.precompile_models()`, or set STABLEHLOMODELS_CACHE=off to silence this."
    catch err
        filter!(!=(root), LOAD_PATH)
        @warn "StableHLOModels: could not load the JIT cache; continuing without it." exception = err
    finally
        Base.LOADING_CACHE[] = outer_cache
    end
    return nothing
end

"""
    clear_cache(; project = Base.active_project())

Delete the JIT cache for `project`. (Compiled images under `~/.julia/compiled` are reclaimed by
`Pkg.gc()` like any other.) Public, not exported.
"""
function clear_cache(; project::AbstractString=Base.active_project())
    rm(_cache_root(abspath(project)); force=true, recursive=true)
    return nothing
end

# Load the cache once this package, and anything still loading around it, has finished loading.
# Requiring it from `__init__` directly is a cycle (the cache depends on this package), which Julia
# reports as a deadlock; a package callback that waits until no load is in flight is the hook Julia's
# own extension loading uses.
const _CACHE_LOADED = Ref(false)
function _deferred_load(::Base.PkgId)
    _CACHE_LOADED[] && return
    isempty(Base.package_locks) || return
    # The flag, not removal from `Base.package_callbacks`: Base iterates that vector in place while
    # calling each callback, so deleting this one from inside it would make Base skip the callback that
    # follows (another package's hook). Once loaded this is a one-comparison no-op.
    _CACHE_LOADED[] = true
    load_cache()
    return
end

function _init_model_cache()
    Base.generating_output() && return
    push!(Base.package_callbacks, _deferred_load)
    return
end
