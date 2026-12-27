println("\n" * "-"^60)
println("Testing the blocked ghost points against those of one line at a time...")
println("-"^60)

# Data on [-1, 1]^N in the element type T. `:smooth` data pass the :detect test, `:noisy`
# data fail it, and `:mixed` data are noisy near the corners only, so that accepted and
# rejected lines lie next to each other in one block.
function blocked_test_data(::Type{T}, sizes::NTuple{N,Int}, kind::Symbol) where {T,N}
    noise = stable_rand(sum(sizes), sizes...)
    data = zeros(T, sizes)
    for index in CartesianIndices(data)
        x = ntuple(d -> -1 + 2 * (index[d] - 1) / (sizes[d] - 1), Val(N))
        value = 1 / (1 + 25 * sum(abs2, x)) + sin(sum(d -> d * x[d], 1:N))
        near_corner = all(d -> abs(x[d]) > 0.4, 1:N)
        if kind === :noisy || (kind === :mixed && near_corner)
            value += noise[index]
        end
        data[index] = value
    end
    return data
end

# The coefficient array with every ghost point formed one line at a time: the reference
function per_line_test_coefs(data::Array{T,N}, h, eqs, bc, kernels) where {T,N}
    CI = ConvolutionInterpolations
    coefs = zeros(T, ntuple(d -> size(data, d) + 2 * (eqs[d] - 1), Val(N)))
    coefs[ntuple(d -> eqs[d]:(eqs[d] + size(data, d) - 1), Val(N))...] = data
    workspace = CI.BoundaryWorkspace(T, Val(N), maximum(eqs), maximum(size(data)))
    for dim in 1:N
        CI.apply_boundary_conditions_for_dim!(coefs, data, dim, h, eqs[dim], bc,
                                              kernels[dim], workspace, size(data),
                                              size(data, dim) - 1, Val(false))
    end
    return coefs
end

# The coefficient array of the package and the reference, for the same data
function blocked_and_per_line(::Type{T}, sizes::NTuple{N,Int}, kernels, bc,
                              kind::Symbol) where {T,N}
    CI = ConvolutionInterpolations
    data = blocked_test_data(T, sizes, kind)
    eqs = ntuple(d -> CI.get_equations_for_degree(kernels[d]), Val(N))
    h = ntuple(d -> T(2) / (sizes[d] - 1), Val(N))
    blocked = CI.create_convolutional_coefs(data, h, eqs, bc, kernels, Val(false))
    return blocked, per_line_test_coefs(data, h, eqs, bc, kernels)
end

@testset "blocked ghost points" begin
    detect = (:detect, :detect)
    kinds = (:smooth, :mixed, :noisy)

    @testset "the mixed data have accepted and rejected lines" begin
        println("    - both decisions of :detect occur in the mixed data...")
        # a rejected line has the ghost values of the linear rule, an accepted one has not
        sizes = (30, 71, 25)
        kernels = (:b5, :b5, :b5)
        linear = (:linear, :linear)
        coefs, _ = blocked_and_per_line(Float64, sizes, kernels, (detect, detect, detect),
                                        :mixed)
        coefs_linear, _ = blocked_and_per_line(Float64, sizes, kernels,
                                               (linear, linear, linear), :mixed)
        num_ghost = div(size(coefs, 1) - sizes[1], 2)
        # the first ghost point of every line along dimension 1 through the data
        lines = (num_ghost, (num_ghost + 1):(num_ghost + sizes[2]),
                 (num_ghost + 1):(num_ghost + sizes[3]))
        num_rejected = count(coefs[lines...] .== coefs_linear[lines...])
        @test 0 < num_rejected < sizes[2] * sizes[3]
    end

    @testset "every kernel" begin
        println("    - every kernel in 3D, blocks full and partly filled...")
        for kernel in (:a3, :a4, :a5, :a7, :b5, :b7, :b9, :b11, :b13), kind in kinds
            blocked, per_line = blocked_and_per_line(
                Float64, (30, 71, 25), (kernel, kernel, kernel), (detect, detect, detect),
                kind)
            @test blocked == per_line
        end
    end

    @testset "kernels and rules per dimension and side" begin
        println("    - different sizes, kernels and rules in 2D, 3D and 4D...")
        for kind in kinds
            blocked, per_line = blocked_and_per_line(
                Float64, (140, 33), (:b5, :a3), ((:quadratic, :detect), (:linear, :poly)),
                kind)
            @test blocked == per_line
            blocked, per_line = blocked_and_per_line(
                Float64, (30, 71, 25), (:b7, :a4, :b13),
                ((:detect, :linear), (:poly, :detect), (:quadratic, :poly)), kind)
            @test blocked == per_line
            blocked, per_line = blocked_and_per_line(
                Float64, (12, 15, 11, 13), (:b5, :a4, :b7, :a3),
                (detect, (:poly, :linear), detect, detect), kind)
            @test blocked == per_line
        end
    end

    @testset "dimensions without ghost points and periodic dimensions" begin
        println("    - beside a linear kernel and beside a periodic dimension...")
        periodic = (:periodic, :periodic)
        for kind in kinds
            # the dimension without ghost points first, in the middle and last
            for kernels in ((:a1, :b5, :b7), (:b5, :a1, :b7), (:b5, :b7, :a1))
                blocked, per_line = blocked_and_per_line(
                    Float64, (20, 23, 14), kernels, (detect, detect, detect), kind)
                @test blocked == per_line
            end
            # the periodic dimension first, in the middle and last
            for bc in ((periodic, detect, detect), (detect, periodic, detect),
                       (detect, detect, periodic))
                blocked, per_line = blocked_and_per_line(
                    Float64, (20, 23, 14), (:b5, :b7, :a4), bc, kind)
                @test blocked == per_line
            end
        end
    end

    @testset "element types" begin
        println("    - Float32 and BigFloat...")
        for T in (Float32, BigFloat), kind in kinds
            blocked, per_line = blocked_and_per_line(
                T, (20, 23, 14), (:b5, :b7, :a4), (detect, detect, detect), kind)
            @test eltype(blocked) == T
            @test blocked == per_line
        end
    end

    @testset "few data values" begin
        println("    - too few values for the polynomial, its test or the wide rule...")
        poly = (:poly, :poly)
        for sizes in ((3, 3), (5, 20), (20, 5), (8, 8), (9, 7)), rule in (detect, poly)
            blocked, per_line = blocked_and_per_line(
                Float64, sizes, (:b7, :b5), (rule, rule), :smooth)
            @test blocked == per_line
        end
    end
end