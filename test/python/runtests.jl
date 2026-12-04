# Live parity against PyTorch / JAX: export small modules through the PythonCall extension and compare
# forward output and gradients with the framework itself.
#
# Needs a Python with torch, torchax, jax and safetensors (python/requirements.txt):
#     JULIA_PYTHONCALL_EXE=/path/to/python julia --project=test test/runtests.jl python

get(ENV, "JULIA_PYTHONCALL_EXE", "") == "" && error(
    "the `python` test group needs JULIA_PYTHONCALL_EXE to point at a Python with torch, torchax, " *
    "jax and safetensors installed (see python/requirements.txt)")

using PythonCall
import StableHLOModels: Lux
using Test, StableHLOModels

torch = pyimport("torch")
np = pyimport("numpy")
jax = pyimport("jax")
jnp = pyimport("jax.numpy")

_arr(t) = pyconvert(Array, t.detach().cpu().numpy())
_tt(a) = torch.tensor(np.asarray(a))
_rel(a, b) = maximum(abs.(Array(a) .- Array(b))) / max(maximum(abs.(Array(b))), 1.0f-8)

@testset "export_torch" begin
    dev = Lux.reactant_device()
    torch.manual_seed(0)
    mod = torch.nn.Sequential(torch.nn.Linear(6, 12), torch.nn.GELU(), torch.nn.Linear(12, 6))
    x = randn(Float32, 4, 6)
    ctv = randn(Float32, 4, 6)

    mktempdir() do dir
        src = export_torch(mod, (_tt(x),), joinpath(dir, "mlp"); input_names=[:x], output_names=[:y])
        @test output_keys(src) == (:y,)
        @test Set(a.name for a in src.args if a.role === :weight) ==
              Set(["0.weight", "0.bias", "2.weight", "2.bias"])

        ps, st = load_params(src; dev)
        m = CompiledHLOModule(src, (; x=dev(copy(x))), ps, st, (; y=dev(copy(ctv))))

        # The exporter restores the module it was given
        @test pyconvert(String, mod[1].approximate) == "none" && pyconvert(Bool, mod.training)

        # PyTorch, with the tanh GELU that was exported
        torch.nn.Sequential.__setattr__(mod[1], "approximate", "tanh")
        xt = _tt(x).requires_grad_(true)
        yt = mod(xt)
        (yt * _tt(ctv)).sum().backward()

        out, _ = forward(m, (; x=dev(copy(x))), ps, st)
        @test _rel(out.y, _arr(yt)) < 1.0f-4
        g = backward(m, (; x=dev(copy(x))), ps, st, (; y=dev(copy(ctv))))
        @test _rel(g.dinputs.x, _arr(xt.grad)) < 1.0f-3
        @test _rel(getproperty(g.dps, Symbol("0")).weight, _arr(mod[0].weight.grad)) < 1.0f-3
        @test _rel(getproperty(g.dps, Symbol("2")).bias, _arr(mod[2].bias.grad)) < 1.0f-3

        @test_throws Exception export_torch(mod, (_tt(x),), joinpath(dir, "mlp"); input_names=[:x])  # exists
    end
end

@testset "export_torch_stack" begin
    dev = Lux.reactant_device()
    torch.manual_seed(2)
    blocks = [torch.nn.Linear(8, 8) for _ in 1:4]
    # a residual wrapper, so the carry maps to a carry
    pyexec("""
    import torch
    class Res(torch.nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.lin = lin
        def forward(self, x):
            return x + torch.tanh(self.lin(x))
    """, Main)
    Res = pyeval("Res", Main)
    rb = [Res(b) for b in blocks]
    x = randn(Float32, 5, 8)
    ctv = randn(Float32, 5, 8)

    mktempdir() do dir
        for cs in (1, 2)
            src = export_torch_stack(rb, (_tt(x),), joinpath(dir, "stack$cs"); chunk_size=cs,
                                     input_names=[:x], output_names=[:x])
            ps, st = load_params(src; dev)
            s = CompiledHLOStack(src, (; x=dev(copy(x))), ps, st, (; x=dev(copy(ctv))); depth=4, chunk_size=cs)

            xt = _tt(x).requires_grad_(true)
            yt = xt
            for b in rb
                b.zero_grad()          # torch accumulates .grad across the chunk_size loop
                yt = b(yt)
            end
            (yt * _tt(ctv)).sum().backward()

            out, _ = forward(s, (; x=dev(copy(x))), ps, st)
            @test _rel(out.x, _arr(yt)) < 1.0f-4
            g = backward(s, (; x=dev(copy(x))), ps, st, (; x=dev(copy(ctv))))
            @test _rel(g.dinputs.x, _arr(xt.grad)) < 1.0f-3
            @test _rel(g.dps.blocks.block_3.lin.weight, _arr(blocks[3].weight.grad)) < 1.0f-3
        end
    end
end

@testset "topk is made differentiable by the rewrite" begin
    dev = Lux.reactant_device()
    torch.manual_seed(3)
    pyexec("""
    import torch
    class TopK(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor([1.5]))
        def forward(self, s):
            v, i = torch.topk(s * self.scale, s.shape[-1], dim=-1)
            return (v * torch.arange(s.shape[-1], dtype=v.dtype)).sum(dim=-1)
    """, Main)
    mod = pyeval("TopK()", Main)
    x = randn(Float32, 1, 4, 4)
    ctv = randn(Float32, 1, 4)
    mktempdir() do dir
        src = export_torch(mod, (_tt(x),), joinpath(dir, "topk"); input_names=[:s], output_names=[:o])
        @test occursin("topk_grad_safe", src.text)
        ps, st = load_params(src; dev)
        m = CompiledHLOModule(src, (; s=dev(copy(x))), ps, st, (; o=dev(copy(ctv))))
        xt = _tt(x).requires_grad_(true)
        (mod(xt) * _tt(ctv)).sum().backward()
        out, _ = forward(m, (; s=dev(copy(x))), ps, st)
        @test _rel(out.o, _arr(mod(_tt(x)))) < 1.0f-4
        g = backward(m, (; s=dev(copy(x))), ps, st, (; o=dev(copy(ctv))))
        @test _rel(g.dinputs.s, _arr(xt.grad)) < 1.0f-3
    end
end

@testset "export_jax" begin
    dev = Lux.reactant_device()
    pyexec("""
    import jax.numpy as jnp
    def fn(p, x):
        return jnp.tanh(x @ p["fc"]["w"] + p["fc"]["b"])
    """, Main)
    fn = pyeval("fn", Main)
    W, b = randn(Float32, 6, 3), randn(Float32, 3)
    x = randn(Float32, 4, 6)
    ctv = randn(Float32, 4, 3)
    params = pydict(Dict("fc" => pydict(Dict("w" => jnp.asarray(W), "b" => jnp.asarray(b)))))
    mktempdir() do dir
        src = export_jax(fn, params, (jnp.asarray(x),), joinpath(dir, "jaxfn"); input_names=[:x], output_names=[:y])
        @test Set(a.name for a in src.args if a.role === :weight) == Set(["fc.w", "fc.b"])
        ps, st = load_params(src; dev)
        m = CompiledHLOModule(src, (; x=dev(copy(x))), ps, st, (; y=dev(copy(ctv))))
        y = tanh.(x * W .+ b')
        out, _ = forward(m, (; x=dev(copy(x))), ps, st)
        @test _rel(out.y, y) < 1.0f-5
        g = backward(m, (; x=dev(copy(x))), ps, st, (; y=dev(copy(ctv))))
        δ = ctv .* (1 .- y .^ 2)
        @test _rel(g.dinputs.x, δ * W') < 1.0f-4
        @test _rel(g.dps.fc.w, x' * δ) < 1.0f-4
    end
end
