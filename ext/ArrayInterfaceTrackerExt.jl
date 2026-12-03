module ArrayInterfaceTrackerExt

using ArrayInterface
import Tracker

function ArrayInterface.untracked_zero(::Type{<:Tracker.TrackedReal{T}}) where {T}
    ArrayInterface.untracked_zero(T)
end
function ArrayInterface.untracked_zero(x::Tracker.TrackedReal)
    ArrayInterface.untracked_zero(Tracker.data(x))
end
function ArrayInterface.untracked_zero(x::Tracker.TrackedArray)
    ArrayInterface.untracked_zero(Tracker.data(x))
end

ArrayInterface.ismutable(::Type{<:Tracker.TrackedArray}) = false
ArrayInterface.ismutable(T::Type{<:Tracker.TrackedReal}) = false
ArrayInterface.can_setindex(::Type{<:Tracker.TrackedArray}) = false
ArrayInterface.fast_scalar_indexing(::Type{<:Tracker.TrackedArray}) = false
function ArrayInterface.aos_to_soa(x::AbstractArray{<:Tracker.TrackedReal, N}) where {N}
    Tracker.collect(x)
end

function ArrayInterface.restructure(x::Array, y::Tracker.TrackedArray)
    reshape(y, Base.size(x)...)
end
function ArrayInterface.restructure(x::Tracker.TrackedArray, y::Tracker.TrackedArray)
    reshape(y, Base.size(x)...)
end
function ArrayInterface.restructure(
        x::Tracker.TrackedArray, y::AbstractArray{<:Tracker.TrackedReal}
)
    reshape(ArrayInterface.aos_to_soa(y), Base.size(x)...)
end
function ArrayInterface.restructure(x::Array, y::Array{<:Tracker.TrackedReal})
    reshape(y, Base.size(x)...)
end

end # module
