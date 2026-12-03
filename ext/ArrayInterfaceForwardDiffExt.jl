module ArrayInterfaceForwardDiffExt

using ArrayInterface: ArrayInterface
using ForwardDiff: ForwardDiff, Dual

function ArrayInterface.untracked_zero(::Type{<:Dual{T, V}}) where {T, V}
    ArrayInterface.untracked_zero(V)
end
ArrayInterface.untracked_zero(x::Dual) = ArrayInterface.untracked_zero(ForwardDiff.value(x))

end
