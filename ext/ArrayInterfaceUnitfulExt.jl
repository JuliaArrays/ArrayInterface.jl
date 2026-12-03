module ArrayInterfaceUnitfulExt

using ArrayInterface: ArrayInterface
using Unitful: AbstractQuantity

function ArrayInterface.untracked_zero(::Type{<:AbstractQuantity{T, D, U}}) where {T, D, U}
    V = typeof(ArrayInterface.untracked_zero(T))
    return zero(AbstractQuantity{V, D, U})
end
function ArrayInterface.untracked_zero(::Type{<:AbstractQuantity{T, D}}) where {T, D}
    V = typeof(ArrayInterface.untracked_zero(T))
    return zero(AbstractQuantity{V, D})
end
function ArrayInterface.untracked_zero(x::AbstractQuantity)
    return ArrayInterface.untracked_zero(typeof(x))
end

end
