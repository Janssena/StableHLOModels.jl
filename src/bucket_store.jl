# ── saving the bucket set ───────────────────────────────────────────────────────────────────────
#
# What a bucketed model can keep between sessions: WHICH sizes were compiled, and the ladder policy that
# chose them. Not the executables (the compile store, `compile_store.jl`, keeps those, if enabled) and
# not the weights (the model package already loads them, and `save_hlo` checkpoints them when wanted). A
# new session therefore needs the same three things it needed the first time, the builder, `ps` and `st`,
# and gets the saved sizes back as DECLARED buckets:
#
#     save_buckets("alphafold2_buckets.toml", bm)
#     bm = load_buckets("alphafold2_buckets.toml", build, ps, st; run = my_predict)
#     bm(inputs)        # picks a saved bucket, pads, compiles it on first use
#
# so the first fold in the new session compiles a size that is known to be useful, rather than inventing
# one from the input, and every later input reuses it. `warm = true` compiles them all up front instead.
#
# One plain-text TOML file, readable without Julia.

const BUCKET_FORMAT_VERSION = "1"

_toml_value(x::Integer) = Int(x)
_toml_value(x::AbstractFloat) = Float64(x)
_toml_value(x::NamedTuple) = Dict{String,Any}(string(k) => _toml_value(v) for (k, v) in pairs(x))
_toml_value(x) = x

_from_toml(x::Integer) = Int(x)
_from_toml(x::AbstractFloat) = Float64(x)
_from_toml(d::AbstractDict) = (; (Symbol(k) => _from_toml(v) for (k, v) in sort!(collect(d); by=first))...)
_from_toml(x) = x

"""
    save_buckets(path, bm::BucketedModel) -> path

Write the bucket set of `bm` (the compiled and the declared buckets, how long each compile took, the
ladder policy and the architecture name) to the TOML file `path`. The weights and the executables are not
saved: see [`load_buckets`](@ref).
"""
function save_buckets(path::AbstractString, bm::BucketedModel)
    l = bm.ladder
    entries = lock(bm.lock) do
        built = [Dict{String,Any}("dims" => _toml_value(b), "built" => true,
            "seconds" => get(bm.seconds, b, 0.0)) for b in sort!(collect(keys(bm.built)); by=b -> collect(values(b)))]
        declared = [Dict{String,Any}("dims" => _toml_value(b), "built" => false, "seconds" => 0.0)
                    for b in bm.declared]
        vcat(built, declared)
    end
    doc = Dict{String,Any}(
        "format" => BUCKET_FORMAT_VERSION,
        "name" => bm.name === nothing ? "" : string(bm.name isa StaticSymbol ? Static.known(bm.name) : bm.name),
        "stablehlomodels" => string(pkgversion(@__MODULE__)),
        "julia" => string(VERSION),
        "ladder" => Dict{String,Any}("step" => _toml_value(l.step), "growth" => l.growth,
            "max_waste" => l.max_waste, "cost_exponent" => l.cost_exponent),
        "bucket" => entries,
    )
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        TOML.print(io, doc)
    end
    return path
end

"""
    load_buckets(path, builder, ps, st; warm = false, kwargs...) -> BucketedModel

A [`BucketedModel`](@ref) with the bucket set saved in `path`: every saved bucket becomes a declared one, and
the saved ladder policy and architecture `name` are restored (a keyword argument given here wins).
`builder`, `ps`, `st` and the other keywords are those of the constructor; they are the things a new session
has to supply because the file does not hold them.

Declared buckets are compiled when an input first needs one. With `warm = true` they are all compiled now,
which needs `template = ...` example inputs to pad.

Throws on a file of another format version.
"""
function load_buckets(path::AbstractString, builder, ps, st; warm::Bool=false, kwargs...)
    doc = TOML.parsefile(path)
    get(doc, "format", nothing) == BUCKET_FORMAT_VERSION || throw(ArgumentError(
        "$path is a bucket file of format $(repr(get(doc, "format", nothing))), but this version reads " *
        "format $(repr(BUCKET_FORMAT_VERSION)). Re-create it with `save_buckets`."))
    kw = Dict{Symbol,Any}(kwargs)
    lad = doc["ladder"]
    haskey(kw, :ladder) || (kw[:ladder] = ShapeLadder(; step=_from_toml(lad["step"]), growth=lad["growth"],
        max_waste=lad["max_waste"], cost_exponent=lad["cost_exponent"]))
    haskey(kw, :name) || isempty(doc["name"]) || (kw[:name] = Symbol(doc["name"]))
    buckets = [_from_toml(e["dims"]) for e in get(doc, "bucket", [])]
    bm = BucketedModel(builder, ps, st; kw..., buckets)
    warm && warm!(bm, buckets...)
    return bm
end
