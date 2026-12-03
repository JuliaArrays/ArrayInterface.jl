using ArrayInterface, ReverseDiff, Tracker, Test, JLArrays
using ArrayInterface: untracked_zero
using ForwardDiff: ForwardDiff, Dual
using Unitful: Quantity, dimension, @u_str

@testset "untracked_zero" begin
    tracked = (ReverseDiff.track(2.0f0), Tracker.TrackedReal(2.0f0), Dual(2.0f0, 1.0f0))
    for x in (2.0f0, tracked..., map(x -> Dual(x, x), tracked)...)
        @test @inferred(untracked_zero(x)) === 0.0f0
        @test @inferred(untracked_zero(typeof(x))) === 0.0f0
        @test untracked_zero(complex(x, x)) === complex(0.0f0, 0.0f0)
        @test untracked_zero(typeof(complex(x, x))) === complex(0.0f0, 0.0f0)

        quantity = x * u"cm"
        @test untracked_zero(quantity) === 0.0f0u"cm"
        @test untracked_zero(typeof(quantity)) === 0.0f0u"cm"
    end
    temperature = Dual(20.0f0, 1.0f0) * u"°C"
    @test untracked_zero(temperature) === zero(20.0f0u"°C")
    @test untracked_zero(typeof(temperature)) === zero(typeof(20.0f0u"°C"))
    @test untracked_zero(Quantity{typeof(tracked[3]), dimension(1u"cm")}) === 0.0f0u"m"
    @test untracked_zero(fill(tracked[3] * u"cm", 2)) == [0.0f0u"cm", 0.0f0u"cm"]

    data = reshape(Float32.(1:6), 2, 3)
    for prototype in (
        data, ReverseDiff.track(data), Tracker.TrackedArray(data),
        map(x -> fill(x, 2, 3), tracked)...
    )
        z = @inferred untracked_zero(prototype)
        @test z isa Matrix{Float32}
        @test axes(z) == axes(prototype)
        @test all(iszero, z)
        z[1] = -1.0f0
        @test prototype[1] != -1.0f0
    end
    empty = Matrix{typeof(tracked[1])}(undef, 0, 3)
    @test untracked_zero(empty) isa Matrix{Float32}
    @test size(untracked_zero(empty)) == (0, 3)

    gpu = Tracker.TrackedArray(JLArray(data))
    gpu_zero = untracked_zero(gpu)
    @test gpu_zero isa JLArray{Float32, 2}
    @test Array(gpu_zero) == zeros(Float32, size(data))

    f(x) = x * untracked_zero(x) + 2.0f0 * x
    @test ForwardDiff.derivative(f, 3.0f0) == 2.0f0
    @test ReverseDiff.gradient(x -> f(only(x)), [3.0f0]) == [2.0f0]
    @test Tracker.data(only(Tracker.gradient(f, 3.0f0))) == 2.0f0
end

x = ReverseDiff.track([4.0])
@test ArrayInterface.aos_to_soa(x) isa ReverseDiff.TrackedArray
x = reshape([ReverseDiff.track(rand(1, 1, 1))[1]], 1, 1, 1)
@test ArrayInterface.aos_to_soa(x) isa ReverseDiff.TrackedArray
@test ndims(ArrayInterface.aos_to_soa(x)) == 3
x = reduce(vcat, ReverseDiff.track([4.0, 4.0]))
@test ArrayInterface.aos_to_soa(x) isa ReverseDiff.TrackedArray
x = [ReverseDiff.track([4.0])[1]]
@test ArrayInterface.aos_to_soa(x) isa ReverseDiff.TrackedArray
x = reduce(vcat, ReverseDiff.track([4.0, 4.0]))
x = [x[1], x[2]]
@test ArrayInterface.aos_to_soa(x) isa ReverseDiff.TrackedArray

x = Tracker.TrackedArray([4.0])
@test ArrayInterface.aos_to_soa(x) isa Tracker.TrackedArray
x = [Tracker.TrackedArray([4.0])[1]]
@test ArrayInterface.aos_to_soa(x) isa Tracker.TrackedArray
x = Tracker.TrackedArray([4.0, 4.0])
@test ArrayInterface.aos_to_soa(x) isa Tracker.TrackedArray
x = reduce(vcat, Tracker.TrackedArray([4.0, 4.0]))
x = [x[1], x[2]]
@test ArrayInterface.aos_to_soa(x) isa Tracker.TrackedArray

x = rand(4)
y = Tracker.TrackedReal.(rand(2, 2))
@test ArrayInterface.restructure(x, y) isa Array
@test eltype(ArrayInterface.restructure(x, y)) <: Tracker.TrackedReal
@test size(ArrayInterface.restructure(x, y)) == (4,)
y = Tracker.TrackedArray(rand(2, 2))
@test ArrayInterface.restructure(x, y) isa Tracker.TrackedArray
@test size(ArrayInterface.restructure(x, y)) == (4,)
x = Tracker.TrackedArray(rand(4))
@test ArrayInterface.restructure(x, y) isa Tracker.TrackedArray
@test size(ArrayInterface.restructure(x, y)) == (4,)
y = Tracker.TrackedReal.(rand(2, 2))
@test ArrayInterface.restructure(x, y) isa Tracker.TrackedArray
@test size(ArrayInterface.restructure(x, y)) == (4,)

x = rand(4)
y = ReverseDiff.track(rand(2, 2))
@test ArrayInterface.restructure(x, y) isa ReverseDiff.TrackedArray
@test size(ArrayInterface.restructure(x, y)) == (4,)
x = ReverseDiff.track(rand(4))
@test ArrayInterface.restructure(x, y) isa ReverseDiff.TrackedArray
@test size(ArrayInterface.restructure(x, y)) == (4,)
y = ReverseDiff.track.(rand(2, 2))
@test ArrayInterface.restructure(x, y) isa ReverseDiff.TrackedArray
@test size(ArrayInterface.restructure(x, y)) == (4,)
x = rand(4)
@test ArrayInterface.restructure(x, y) isa Array
@test eltype(ArrayInterface.restructure(x, y)) <: ReverseDiff.TrackedReal
@test size(ArrayInterface.restructure(x, y)) == (4,)

@testset "restructure GPUArraysCore + Tracker" begin
    target = JLArray(reshape(Float32.(1:6), 2, 3))
    src = JLArray(copy(vec(Array(target))))
    src_cpu = Array(src)

    yr = ArrayInterface.restructure(target, src)
    @test yr isa JLArray
    @test size(yr) == (2, 3)
    @test Array(yr) == reshape(Array(src), 2, 3)

    y, back = Tracker.forward(src) do t
        r = ArrayInterface.restructure(target, t)
        @test Tracker.data(r) isa JLArray
        @test size(r) == (2, 3)
        sum(r)
    end
    dx = only(back(1.0f0))
    @test Tracker.data(y) == 21.0f0
    @test Array(Tracker.data(dx)) == ones(Float32, 6)

    y_cpu, back_cpu = Tracker.forward(src_cpu) do t
        r = ArrayInterface.restructure(target, t)
        @test Tracker.data(r) isa JLArray
        @test size(r) == (2, 3)
        sum(r)
    end
    dx_cpu = only(back_cpu(1.0f0))
    @test Tracker.data(y_cpu) == 21.0f0
    @test dx_cpu == ones(Float32, 6)
end
