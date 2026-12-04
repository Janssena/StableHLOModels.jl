# The JIT cache machinery (src/model_cache.jl), in-process: dispatch, validation, location, the
# generated package. The end-to-end build is `model_cache_e2e.test.jl`.

import StableHLOModels as S
using Static: StaticSymbol, static
using TOML: TOML

const CALLS = Tuple{Symbol,Bool,DataType}[]
S.precompile_workload(::StaticSymbol{:_toy_a}; backward::Bool, precision::Type=Float32) =
    push!(CALLS, (:_toy_a, backward, precision))
S.precompile_workload(::StaticSymbol{:_toy_b}; backward::Bool) = push!(CALLS, (:_toy_b, backward, Float32))
S.supports_precision(::StaticSymbol{:_toy_a}, ::Type{Float16}) = true

@testset "workload dispatch" begin
    @test issubset([:_toy_a, :_toy_b], S.available_models())

    empty!(CALLS)
    @test S._run_workloads((:_toy_a,); backward=false) == [:_toy_a]
    @test CALLS == [(:_toy_a, false, Float32)]

    # An empty selection means every available model, and `backward` reaches each of them.
    empty!(CALLS)
    built = S._run_workloads((); backward=true)
    @test issubset([:_toy_a, :_toy_b], built)
    @test issubset([(:_toy_a, true, Float32), (:_toy_b, true, Float32)], CALLS)

    # Precisions: only a model that declares one is built in it; the others are skipped.
    empty!(CALLS)
    S._run_workloads((:_toy_a, :_toy_b); backward=true, precisions=(Float32, Float16))
    @test (:_toy_a, true, Float16) in CALLS
    @test !any(c -> c[1] === :_toy_b && c[3] === Float16, CALLS)

    # An unknown symbol fails before ANY workload runs, and names what is available.
    empty!(CALLS)
    err = try
        S._run_workloads((:_toy_a, :no_such_model); backward=true); nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("no_such_model", err.msg) && occursin("_toy_a", err.msg)
    @test isempty(CALLS)

    # A script stands in for the models: nothing is selected, and nothing is an error.
    empty!(CALLS)
    @test S._run_workloads((); backward=true, script=true) == Symbol[]
    @test isempty(CALLS)
end

@testset "argument checks" begin
    @test_throws ArgumentError precompile_models(; precisions=(Int,))
    @test_throws ArgumentError precompile_models(; script=joinpath(tempdir(), "no_such_script.jl"))
    mktempdir() do dir
        @test_throws ErrorException precompile_models(; project=joinpath(dir, "Project.toml"))
        write(joinpath(dir, "Project.toml"), "")
        @test_throws ErrorException precompile_models(; project=joinpath(dir, "Project.toml"))  # no Manifest
    end
end

@testset "cache location" begin
    a, b = "/tmp/envA/Project.toml", "/tmp/envB/Project.toml"
    @test S._cache_uuid(a) == S._cache_uuid(a)
    @test S._cache_uuid(a) != S._cache_uuid(b)
    withenv("STABLEHLOMODELS_CACHE_DIR" => "/tmp/somewhere") do
        @test S.model_cache_dir() == "/tmp/somewhere"
        @test startswith(S._cache_root(a), "/tmp/somewhere")
    end
    withenv("STABLEHLOMODELS_CACHE_DIR" => nothing) do
        @test S.model_cache_dir() == joinpath(first(DEPOT_PATH), "stablehlomodels", "model_cache")
    end
end

@testset "generated cache package" begin
    mktempdir() do root
        deps = Dict("StableHLOModels" => string(S.SELF_UUID),
                    "PrecompileTools" => string(S.PRECOMPILETOOLS_UUID))
        uuid = S._cache_uuid("/tmp/envA/Project.toml")
        dir = S._write_cache_package(root, uuid, deps, (:_toy_a,), false)
        proj = TOML.parsefile(joinpath(dir, "Project.toml"))
        @test proj["name"] == S.CACHE_NAME
        @test proj["uuid"] == string(uuid)
        @test proj["deps"] == deps
        src = read(joinpath(dir, "src", "$(S.CACHE_NAME).jl"), String)
        @test all(occursin("import $d", src) for d in keys(deps))
        @test occursin("MODELS_REQUESTED = (:_toy_a,)", src)
        @test occursin("BACKWARD = false", src)
        @test !occursin("include(", src)
        @test Meta.parseall(src) isa Expr

        script = joinpath(root, "warmup.jl")
        write(script, "1 + 1\n")
        dir = S._write_cache_package(root, uuid, deps, (), true, (Float32, Float16), script)
        src = read(joinpath(dir, "src", "$(S.CACHE_NAME).jl"), String)
        @test occursin("include($(repr(script)))", src)
        @test occursin("PRECISIONS = (Float32, Float16,)", src)
        @test occursin("script=true", src)
        @test Meta.parseall(src) isa Expr
    end
end

@testset "load_cache without a cache" begin
    mktempdir() do dir
        withenv("STABLEHLOMODELS_CACHE_DIR" => dir) do
            @test S.load_cache() === nothing
        end
    end
    withenv("STABLEHLOMODELS_CACHE" => "off") do
        @test S.load_cache() === nothing
    end
    mktempdir() do dir
        withenv("STABLEHLOMODELS_CACHE_DIR" => dir) do
            @test S.clear_cache() === nothing      # nothing to remove is not an error
        end
    end
end

@testset "build environment hooks" begin
    f() = Dict("MY_SESSION_SETTING" => "from-hook")
    S.register_build_env!(f); S.register_build_env!(f)
    @test count(==(f), S.BUILD_ENV_HOOKS) == 1
    filter!(!=(f), S.BUILD_ENV_HOOKS)
end
