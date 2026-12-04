# Run the default (cpu) groups:   julia --project=test test/runtests.jl
# One group:                      julia --project=test test/runtests.jl cpu
# Python parity group (opt-in):   julia --project=test test/runtests.jl python
# Some sections:                  julia --project=test test/runtests.jl machinery import
# JIT cache build (opt-in, slow): julia --project=test test/runtests.jl cache
#
# Groups:
#   cpu     needs no GPU and no Python; Reactant's CPU client only. Runs by default.
#   cache   builds the per-environment JIT cache in a throwaway environment and checks that fresh
#           sessions load and use it (a few minutes), so it is opt-in.
#   python  exports small PyTorch / JAX modules on the fly and checks parity against them. Needs
#           PythonCall with torch, torchax and jax installed (see test/python/), so it is opt-in.

import StableHLOModels: Lux
import Random

using Test, StableHLOModels

const CPU_SECTIONS = ["machinery", "keyed_io", "checkpoints", "import", "rewrites", "bucketing", "compile_store", "jit_cache", "loss_cotangent", "thunk_call"]
const PYTHON_SECTIONS = ["python"]
const CACHE_SECTIONS = ["jit_cache_e2e", "compile_store_e2e"]
const GROUPS = ["cpu", "python", "cache"]
known = [GROUPS; CPU_SECTIONS; PYTHON_SECTIONS; CACHE_SECTIONS]
unknown = setdiff(ARGS, known)
isempty(unknown) || error("unknown test section(s) $unknown; known: $known")

# No arguments means the cpu group; `python` is never implied.
selected(name, groups...) = isempty(ARGS) ? name in CPU_SECTIONS : (name in ARGS || any(in(ARGS), groups))
cpu(name) = selected(name, "cpu")
python(name) = selected(name, "python")
cache(name) = selected(name, "cache")

@testset "StableHLOModels.jl" begin
    cpu("machinery") && @testset "Machinery" begin
        include("machinery.test.jl")
    end

    cpu("keyed_io") && @testset "Keyed array I/O" begin
        include("keyed_io.test.jl")
    end

    cpu("checkpoints") && @testset "Checkpoints" begin
        include("save.test.jl")
        include("save_build.test.jl")
    end

    cpu("import") && @testset "StableHLO import" begin
        include("import.test.jl")
    end

    cpu("rewrites") && @testset "Differentiability rewrites" begin
        include("rewrites.test.jl")
    end

    cpu("bucketing") && @testset "Shape buckets and padding" begin
        include("bucketing.test.jl")
    end

    cpu("compile_store") && @testset "Compile store" begin
        include("compile_store.test.jl")
    end

    cpu("jit_cache") && @testset "JIT cache" begin
        include("model_cache.test.jl")
    end

    cpu("loss_cotangent") && @testset "Loss cotangent" begin
        include("loss_cotangent.test.jl")
    end

    # Last of the cpu sections: it loads KernelDispatch where the environment has it.
    cpu("thunk_call") && @testset "Generic call path" begin
        include("thunk_call.test.jl")
    end

    cache("compile_store_e2e") && @testset "Compile store, across processes" begin
        include("compile_store_e2e.test.jl")
    end

    cache("jit_cache_e2e") && @testset "JIT cache, end to end" begin
        include("model_cache_e2e.test.jl")
    end

    python("python") && @testset "Python parity" begin
        include("python/runtests.jl")
    end
end
