import StableHLOModels: Lux
import Random

using Test, StableHLOModels

@testset "StableHLOModels.jl" begin
    @testset "Machinery" begin
        include("machinery.test.jl")
    end

    @testset "Keyed array I/O" begin
        include("keyed_io.test.jl")
    end

    @testset "Checkpoints" begin
        include("save.test.jl")
        include("save_build.test.jl")
    end
end
