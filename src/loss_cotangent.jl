# The cotangent seed of a LOSS: what `value_and_gradient(model, inputs, ps, st, loss)` computes.

const _FloatLeaf = Union{AbstractFloat,AbstractArray{<:AbstractFloat}}
const _Tree = Union{NamedTuple,Tuple,AbstractArray{<:AbstractArray}}

_host(x::AbstractArray{<:AbstractFloat}) = Array(x)
_host(x::Reactant.AbstractConcreteNumber) = Reactant.to_number(x)
_host(x::_Tree) = map(_host, x)
_host(x) = x

# Dot-joined paths of the float leaves of a gradient that are not zero.
function _nonzero_paths!(paths, g, path)
    if g isa _Tree
        foreach(k -> _nonzero_paths!(paths, g[k], "$path.$k"), keys(g))
    elseif g isa _FloatLeaf
        any(!iszero, g) && push!(paths, path)
    end
    return paths
end

"""
    loss_cotangent(loss, outputs, seedable) -> (value, cotangent::NamedTuple)

Differentiate `loss(outputs)` (a scalar) with respect to every float in `outputs`, on the host with
Enzyme, and return its value and the cotangent over the keys in `seedable` (the keys a model's
compiled backward can seed, `ct_keys`).

`outputs` is what the model returned — device buffers are copied to host first. `Bool`, integer and
other non-float entries are constants of the loss. Only a top-level float array or number can be
seeded. Throws, naming them, if the loss depends on any other float in `outputs`, nested ones
(`NamedTuple`s, tuples, arrays of arrays) included: the compiled backward would silently drop that
cotangent. A float the loss means as a constant belongs in the loss closure, not in `outputs`. Values
held in other containers (a `Dict`, a custom struct) are not checked.
"""
function loss_cotangent(loss, outputs::NamedTuple, seedable::Tuple)
    host = _host(outputs)
    # Runtime activity: a loss may mix constant arrays (bin edges, masks) with the active outputs.
    res = Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.ReverseWithPrimal), Const(loss), host)
    da = res.derivs[1]
    ks = Tuple(k for k in seedable if haskey(host, k) && host[k] isa _FloatLeaf)
    stray = String[]
    foreach(k -> k in ks || _nonzero_paths!(stray, da[k], string(k)), keys(host))
    isempty(stray) || throw(ArgumentError(
        "the loss depends on model outputs the compiled backward cannot seed: " *
        "$(join(stray, ", ")) (seedable: $seedable)"))
    return res.val, NamedTuple{ks}(map(k -> da[k], ks))
end
