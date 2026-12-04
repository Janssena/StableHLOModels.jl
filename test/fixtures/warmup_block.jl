# A warm-up script for `precompile_models(; script = ...)`: build and run the committed PyTorch block
# once, the way a real session would. It is `include`d inside the generated cache package, so every
# name it uses is a direct dependency of the environment, and `BACKWARD` is a global of that module.
src = StableHLOModels.StableHLOSource(
    joinpath(pkgdir(StableHLOModels), "test", "fixtures", "torch_block.stablehlo"))
dev = Lux.reactant_device()
ps, st = StableHLOModels.load_params(src; dev)
inp = only(a for a in src.args if a.role === :input)
res = only(src.results)
x() = NamedTuple{(Symbol(inp.name),)}((dev(zeros(Float32, inp.shape...)),))
ct = NamedTuple{(Symbol(res.name),)}((dev(zeros(Float32, res.shape...)),))
m = StableHLOModels.CompiledHLOModule(src, x(), ps, st, ct; compile_backward = BACKWARD)
StableHLOModels.forward(m, x(), ps, st)
BACKWARD && StableHLOModels.backward(m, x(), ps, st, ct)
