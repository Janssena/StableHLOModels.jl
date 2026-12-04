# The JIT cache, end to end, in fresh processes (opt-in group `cache`; a few minutes).
#
# A throwaway environment (this test environment minus PythonCall) and a throwaway cache directory.
# `precompile_models(; script = ...)` builds the cache in a subprocess; separate sessions then check
# that it is loaded, that it removes the JIT cost of the first build, and that outputs are unchanged.

using Pkg: Pkg
using TOML: TOML

const PKG_ROOT = dirname(@__DIR__)
const WARMUP = joinpath(@__DIR__, "fixtures", "warmup_block.jl")

function julia(env, code; extra=Pair{String,String}[])
    cmd = addenv(`$(Base.julia_cmd()) --startup-file=no --project=$env -e $code`, extra...)
    out, err = IOBuffer(), IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout=out, stderr=err))
    return (; ok=success(proc), out=String(take!(out)), err=String(take!(err)))
end

# What a user session does first: build the imported block and run it. Prints whether the cache was
# loaded, the seconds the first build took, and a checksum of the forward output.
const PROBE = """
    import StableHLOModels, Lux, Random
    using StableHLOModels
    id = Base.PkgId(Base.UUID(CACHE_UUID), "StableHLOModels.CACHE_NAME")
    dev = Lux.reactant_device()
    src = StableHLOSource(joinpath(pkgdir(StableHLOModels), "test", "fixtures", "torch_block.stablehlo"))
    ps, st = load_params(src; dev)
    inp = only(a for a in src.args if a.role === :input)
    res = only(src.results)
    x() = NamedTuple{(Symbol(inp.name),)}((dev(rand(Random.Xoshiro(1), Float32, inp.shape...)),))
    ct = NamedTuple{(Symbol(res.name),)}((dev(ones(Float32, res.shape...)),))
    t = @elapsed m = CompiledHLOModule(src, x(), ps, st, ct)
    out, _ = forward(m, x(), ps, st)
    println("CACHE_LOADED=", Base.root_module_exists(id))
    println("FIRST_BUILD=", t)
    println("CHECKSUM=", sum(Array(only(values(out)))))
    """

function probe(env, uuid; extra=Pair{String,String}[])
    code = replace("const CACHE_UUID = $(repr(string(uuid)))\n" * PROBE,
                   "StableHLOModels.CACHE_NAME" => StableHLOModels.CACHE_NAME)
    r = julia(env, code; extra)
    r.ok || error("probe session failed:\n$(r.err)")
    get(k) = only(match(Regex("$k=(.*)"), r.out).captures)
    return (; loaded=get("CACHE_LOADED") == "true", seconds=parse(Float64, get("FIRST_BUILD")),
              checksum=parse(Float64, get("CHECKSUM")), err=r.err)
end

@testset "build, load, use" begin
    mktempdir() do tmp
        env = joinpath(tmp, "env")
        cachedir = joinpath(tmp, "cache")
        mkpath(env)
        # This test environment, without PythonCall (importing it at precompile time would try to
        # resolve a Python), and with an absolute path to the package under test.
        proj = TOML.parsefile(joinpath(@__DIR__, "Project.toml"))
        delete!(proj["deps"], "PythonCall")
        proj["sources"] = Dict("StableHLOModels" => Dict("path" => PKG_ROOT))
        open(io -> TOML.print(io, proj), joinpath(env, "Project.toml"), "w")
        cp(joinpath(@__DIR__, "Manifest.toml"), joinpath(env, "Manifest.toml"))
        r = julia(env, "using Pkg; Pkg.resolve(); Pkg.instantiate()";
                  extra=["JULIA_PKG_OFFLINE" => "true"])
        r.ok || error("could not set up the throwaway environment:\n$(r.err)")

        project = joinpath(env, "Project.toml")
        uuid = StableHLOModels._cache_uuid(project)
        withenv("STABLEHLOMODELS_CACHE_DIR" => cachedir) do
            baseline = probe(env, uuid; extra=["STABLEHLOMODELS_CACHE_DIR" => cachedir])
            @test !baseline.loaded

            built = precompile_models(; script=WARMUP, project, backward=true)
            @test built == Symbol[]                                 # a script, no named models
            info = TOML.parsefile(StableHLOModels._cache_info_path(project))
            @test info["backward"] && info["script"] == WARMUP

            cached = probe(env, uuid; extra=["STABLEHLOMODELS_CACHE_DIR" => cachedir])
            @test cached.loaded
            @test cached.checksum == baseline.checksum              # bit-identical outputs
            @test cached.seconds < baseline.seconds / 2             # the JIT is gone
            @info "first build of the imported block" without_cache = baseline.seconds with_cache = cached.seconds

            off = probe(env, uuid; extra=["STABLEHLOMODELS_CACHE_DIR" => cachedir, "STABLEHLOMODELS_CACHE" => "off"])
            @test !off.loaded
            @test off.checksum == baseline.checksum

            StableHLOModels.clear_cache(; project)
            @test !isdir(StableHLOModels._cache_root(project))
            @test !probe(env, uuid; extra=["STABLEHLOMODELS_CACHE_DIR" => cachedir]).loaded
        end
    end
end
