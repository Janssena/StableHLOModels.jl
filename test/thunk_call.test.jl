# The generic call path (`src/thunk_call.jl`): a compiled program run from a translation of its thunk's call body.
#
# The thunk is the oracle. What has to hold: bit-identical results, the same state of the arguments afterwards
# (donated, mutated, aliased), the same errors, and a return type that is the one asserted at the call. A silent
# fallback to the thunk would pass all of that, so every case also checks that the generic path is available.

import StableHLOModels: Lux, Reactant
import Random
using Test, StableHLOModels, Enzyme

const _SHM = StableHLOModels

# `compile_autodiff` programs, where an environment has a KernelDispatch that makes them. Loaded here, at top level, so
# that the tests below see its methods; it stays out of the other test files (they are run before this one).
const _KD = let id = Base.identify_package("KernelDispatch")
    id === nothing ? nothing : Base.require(id)
end

_dev(x...) = Reactant.to_rarray(x...)
_ones(dims...) = _dev(ones(Float32, dims...))
_range(dims...) = _dev(reshape(collect(Float32, 1:prod(dims)) ./ 7, dims...))

_rtype(::_SHM.CompiledProgram{R}) where {R} = R

# A device array's contents, or the error reading it raises (a donated or deleted buffer).
_read(a) =
    try
        a isa Reactant.ConcretePJRTArray ? Array(a) : Reactant.to_number(a)
    catch e
        sprint(showerror, e)
    end

# Equal types, bits and donation marks, all the way down.
function _same(a, b)
    typeof(a) == typeof(b) || return false
    if a isa Union{Reactant.ConcretePJRTArray,Reactant.ConcretePJRTNumber}
        return a.donated == b.donated && isequal(_read(a), _read(b))
    end
    a isa Union{Tuple,NamedTuple} && return all(map(_same, Tuple(a), Tuple(b)))
    a isa Array && return size(a) == size(b) && all(map(_same, a, b))
    a isa AbstractDict && return keys(a) == keys(b) && all(k -> _same(a[k], b[k]), keys(a))
    (a isa Union{Number,Symbol,AbstractString,Type} || !isstructtype(typeof(a))) && return isequal(a, b)
    return all(i -> _same(getfield(a, i), getfield(b, i)), 1:nfields(a))
end

# Nothing in the generic path may be compiled for this program's own types: they carry its tag.
_specialised_on_tag(program) =
    any(m -> any(s -> s !== nothing && occursin("_reactant#", string(s.specTypes)), Base.specializations(m)),
        methods(program.call))

# `program(args...)` through the generic path against `reference(args...)`, each on its own fresh arguments.
function _check(reference, args_for_compile, make_args)
    program = _SHM._erase(reference, args_for_compile)
    @test program.call !== nothing
    a, b = make_args(), make_args()
    ref = reference(a...)
    out = program(b...)
    @test _same(ref, out)
    @test _same(a, b)
    @test _rtype(program) == typeof(out)
    @test !_specialised_on_tag(program)
    return (; program, a, b, ref, out)
end

function _check(f, make_args)
    args = make_args()
    thunk = Reactant.@compile f(args...)
    r = _check(thunk, args, make_args)
    inferred = Core.Compiler.return_type(thunk, Tuple{map(Core.Typeof, args)...})
    isconcretetype(inferred) && @test _rtype(r.program) == inferred
    return (; r..., thunk)
end

_message(f) =
    try
        f()
        nothing
    catch e
        sprint(showerror, e)
    end

# every kind of result, a passed-through input, a scalar in and out, and empty fields
_forms(x, ps, n) = (; y=ps.w .* x.a .+ n, same=x.b, s=sum(x.a) * n, e=(;), z=nothing, t=(x.a .+ 1, 3),
    v=[x.a .* 2], d=Dict(:k => x.a .* 3))
_forms_args() = ((; a=_range(2, 3), b=_range(2)), (; w=_range(2, 3), k=(;), l=nothing), Reactant.ConcreteRNumber(2.0f0))

_sumsq(w, x) = sum(abs2, w .* x)
_grad(w, x) = Enzyme.gradient(Enzyme.Reverse, _sumsq, w, x)

_twice(x, y) = x .+ 2 .* y
_pair(nt) = (; s=nt.u .+ nt.v)
_mutate(x) = (x .= x .+ 1; x)
_through(x, y) = (x .+ 0, y)
_double(x) = x .* 2

struct _Holder{A}
    q::A
end
_mutate_field(s) = (s.q .= 2 .* s.q; (; s, c=s.q))

"A small block with named inputs and outputs, for the module and the stack."
struct _Block{D} <: Lux.AbstractLuxContainerLayer{(:dense,)}
    dense::D
end
function (b::_Block)(inputs::NamedTuple, ps, st)
    y, st_d = b.dense(inputs.s, ps.dense, st.dense)
    return (; s=inputs.s .+ y), (; dense=st_d)
end

struct _Stack{B} <: Lux.AbstractLuxContainerLayer{(:blocks,)}
    blocks::B
end
function (l::_Stack)(inputs::NamedTuple, ps, st)
    out, st_b = l.blocks(inputs, ps.blocks, st.blocks)
    return out, merge(st, (; blocks=st_b))
end

@testset "forms of a call body" begin
    _check(_forms, _forms_args)
    _check(n -> n * 2, () -> (Reactant.ConcreteRNumber(3.0f0),))
    _check(_grad, () -> (_range(4), _range(4)))
    _check(x -> sum(x), () -> (_range(2, 3),))
end

@testset "aliasing" begin
    # one array reachable by two paths is one parameter
    _check(_twice, () -> (x = _range(3); (x, x)))
    _check(_pair, () -> (x = _range(3); ((; u=x, v=x),)))
    # arguments the program writes to
    r = _check(_mutate, () -> (_range(3),))
    @test Array(r.b[1]) == Array(r.a[1]) == Array(_range(3)) .+ 1
    _check(_mutate_field, () -> (_Holder(_range(3)),))
    # an input passed through shares its buffer with the output, as with the thunk
    r = _check(_through, () -> (_range(3), _range(3)))
    @test (r.out[2].data === r.b[2].data) == (r.ref[2].data === r.a[2].data)
end

# A second wrapper of the same buffer.
_alias(x) = Reactant.ConcretePJRTArray{Float32,1}(getfield(x, :data), size(x))

_bump(x, y) = (x .+= 1; y .+= 2; nothing)

@testset "donation" begin
    # an argument the program writes to is donated: whoever else holds its buffer loses it, as with the thunk
    thunk = Reactant.@compile _mutate(_range(3))
    @test all(thunk.donated_args_mask)
    program = _SHM._erase(thunk, (_range(3),))
    a, b = _range(3), _range(3)
    old_a, old_b = _alias(a), _alias(b)
    thunk(a)
    program(b)
    @test _same(a, b)
    # the old buffer is gone on both paths: reading it raises on newer Reactant, and gives undefined contents on older
    @test (_read(old_a) isa String) == (_read(old_b) isa String)
    @test !isequal(_read(old_a), Array(_range(3))) && !isequal(_read(old_b), Array(_range(3)))

    # an already donated argument is refused
    a, b = _range(3), _range(3)
    Reactant.mark_donated!(a)
    Reactant.mark_donated!(b)
    @test _message(() -> program(b)) == _message(() -> thunk(a)) !== nothing

    # one buffer cannot be donated twice
    thunk = Reactant.@compile _bump(_range(3), _range(3))
    @test all(thunk.donated_args_mask)
    program = _SHM._erase(thunk, (_range(3), _range(3)))
    shared() = (x = _range(3); (x, _alias(x)))
    a, b = shared(), shared()
    @test occursin("Donated buffer", something(_message(() -> thunk(a...)), ""))
    @test occursin("Donated buffer", something(_message(() -> program(b...)), ""))
    @test map(x -> x.donated, a) == map(x -> x.donated, b)
end

@testset "errors and fallbacks" begin
    thunk = Reactant.@compile _double(_range(3))
    program = _SHM._erase(thunk, (_range(3),))
    wrong = _range(4)
    @test _message(() -> program(wrong)) == _message(() -> thunk(wrong)) !== nothing

    # not a `Thunk`: called as it is
    plain = _SHM._erase(x -> x + 1, (1.0,))
    @test plain.call === nothing && plain(1.0) === 2.0

    # an unrecognised form is not translated
    @test _SHM._translate(:(a = identity(args))) !== nothing
    @test _SHM._translate(:(for i in 1:2 end)) === nothing
    @test _SHM._translate(:(UInt8.(args))) === nothing
    @test _SHM._result_type(:(result = some_function(1))) === nothing

    # the switch: the same program, through the thunk
    _SHM.GENERIC_CALL[] = false
    try
        @test Array(program(_range(3))) == 2 .* Array(_range(3))
    finally
        _SHM.GENERIC_CALL[] = true
    end
end

@testset "compiled module, stack and store" begin
    dev = Lux.reactant_device()
    block = _Block(Lux.Dense(4 => 4, tanh))
    ps, st = Lux.setup(Random.Xoshiro(1), block)
    dense_block() = _Block(Lux.Dense(4 => 4, tanh))
    chunk = _Stack(Lux.Chain((; block_1=dense_block())))
    ps_s, st_s = Lux.setup(Random.Xoshiro(2), _Stack(Lux.Chain((; block_1=dense_block(), block_2=dense_block()))))
    inputs() = (; s=_range(4, 3))
    ct() = (; s=_ones(4, 3))

    # forward and backward, with the switch on and off
    function both(m, ps, st)
        run() = (forward(m, inputs(), dev(ps), dev(st))[1], backward(m, inputs(), dev(ps), dev(st), ct()))
        generic = run()
        _SHM.GENERIC_CALL[] = false
        usual = try
            run()
        finally
            _SHM.GENERIC_CALL[] = true
        end
        @test _same(generic, usual)
        return generic
    end

    build() = CompiledHLOModule(block, inputs(), dev(ps), dev(st), ct())
    m = build()
    @test m.fwd.call !== nothing && m.vjp.call !== nothing
    both(m, ps, st)
    @test all(p -> isconcretetype(_rtype(p)), (m.fwd, m.vjp))

    ms = CompiledHLOStack(chunk, inputs(), dev(ps_s), dev(st_s), ct(); depth=2)
    @test ms.fwd.call !== nothing && ms.vjp.call !== nothing
    both(ms, ps_s, st_s)

    # a program rebuilt from the compile store takes the same path (a plain Lux layer: a type from `Main` cannot be keyed)
    dir = mktempdir()
    try
        _SHM.enable_compile_store!(dir)
        layer = Lux.Dense(4 => 4, tanh)
        p, t = Lux.setup(Random.Xoshiro(3), layer)
        stored_build() = CompiledHLOModule(layer, (; a=_range(4, 3)), dev(p), dev(t), (; b=_ones(4, 3)); in_key=:a,
            out_key=:b)
        run(m) = (forward(m, (; a=_range(4, 3)), dev(p), dev(t))[1],
            backward(m, (; a=_range(4, 3)), dev(p), dev(t), (; b=_ones(4, 3))))
        fresh = stored_build()
        hits = _SHM.compile_store_stats().hit
        stored = stored_build()
        @test _SHM.compile_store_stats().hit == hits + 2
        @test stored.fwd.call !== nothing && stored.vjp.call !== nothing
        @test _same(run(stored), run(fresh))
    finally
        _SHM.disable_compile_store!()
        rm(dir; force=true, recursive=true)
    end
end

if _KD === nothing || !isdefined(_KD, :compile_autodiff)
    @info "no KernelDispatch with `compile_autodiff` in this environment: that part of the generic call is not tested"
else
    @testset "compile_autodiff programs" begin
        f(nt, y) = (; p=nt.a .* y, q=(sum(nt.a), nothing))
        g(x, y) = (y .= y .* 2; x .* y)                       # an argument updated in place
        try
            for (fn, make) in ((f, () -> ((; a=_range(2, 3)), _range(2, 3))), (g, () -> (_range(3), _range(3))))
                program = Base.invokelatest(_KD.compile_autodiff, fn, make()...)
                @test !(program isa Reactant.Compiler.Thunk)
                Base.invokelatest(_check, program, make(), make)
            end
        finally
            _SHM.TRACED_COMPILE[] = nothing
        end
    end
end
