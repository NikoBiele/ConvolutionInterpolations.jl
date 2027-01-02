println("\n" * "-"^60)
println("Testing the blocked ghost points against those of one line at a time...")
println("-"^60)

# Data on [-1, 1]^N in the element type T. `:smooth` data take the polynomial rule of
# :detect and `:noisy` data mostly the linear one. `:weak` data have little noise, where the
# quadratic rule is the best on many lines. `:mixed` data are noisy near the corners only,
# so that lines with different rules lie next to each other in one block.
function blocked_test_data(::Type{T}, sizes::NTuple{N,Int}, kind::Symbol) where {T,N}
    noise = stable_rand(sum(sizes), sizes...)
    data = zeros(T, sizes)
    for index in CartesianIndices(data)
        x = ntuple(d -> -1 + 2 * (index[d] - 1) / (sizes[d] - 1), Val(N))
        value = 1 / (1 + 25 * sum(abs2, x)) + sin(sum(d -> d * x[d], 1:N))
        near_corner = all(d -> abs(x[d]) > 0.4, 1:N)
        if kind === :noisy || (kind === :mixed && near_corner)
            value += noise[index]
        elseif kind === :weak
            value += 1e-4 * noise[index]
        end
        data[index] = value
    end
    return data
end

# The ratios that decide between the ghost rules, for one line of data. `position(j)` is the
# index of the data value `j - 1` steps inside the boundary.
function reference_ratios(coefs::Array{T}, position, test, depth::Int,
                          right::Bool) where {T}
    values = [coefs[position(j)] for j in 1:depth]
    # the mean is summed in the order of increasing index, like in the package
    total = zero(T)
    for value in (right ? reverse(values) : values)
        total += value
    end
    mean = total / depth
    return ConvolutionInterpolations._line_ratios(test, j -> values[j] - mean, depth)
end

# The data lines that a line along `dim` is extrapolated from, and how much this amplifies
# noise: a line through the ghost points of an earlier dimension comes from the data values
# that the ghost rule there reads, and a line through data comes from itself only
function reference_parents(line::CartesianIndex{N}, dim::Int, sizes, eqs, bc,
                           kernels) where {N}
    amplification = 1.0f0
    ranges = UnitRange{Int}[line[d]:line[d] for d in 1:N]
    for d in 1:(dim - 1)
        first_data = eqs[d]
        last_data = eqs[d] + sizes[d] - 1
        if first_data <= line[d] <= last_data || bc[d] == (:periodic, :periodic)
            continue
        end
        left = line[d] < first_data
        rule = left ? bc[d][1] : bc[d][2]
        reach, factor = ConvolutionInterpolations._ghost_reach(rule, kernels[d], sizes[d])
        amplification *= Float32(factor)
        if left
            ranges[d] = first_data:(first_data + reach - 1)
        else
            ranges[d] = (last_data - reach + 1):last_data
        end
    end
    return CartesianIndices(Tuple(ranges)), amplification
end

# Fill the ghost points on one side of dimension `dim`, one line at a time
function reference_side!(coefs::Array{T,N}, dim::Int, right::Bool, sizes, eqs, bc,
                         kernels) where {T,N}
    CI = ConvolutionInterpolations
    n = sizes[dim]
    num_ghost = eqs[dim] - 1
    side_rule = right ? bc[dim][2] : bc[dim][1]
    matrix, tested = CI._candidate_rule(side_rule, kernels[dim], n)

    # the index `j - 1` steps inside the boundary on a line, so ghost point g has j = 1 - g
    step(j) = right ? num_ghost + n + 1 - j : num_ghost + j
    position(line, j) = CartesianIndex(ntuple(d -> d == dim ? step(j) : line[d], Val(N)))

    # the later dimensions have no ghost values yet
    lines = CartesianIndices(ntuple(Val(N)) do d
        if d == dim
            return 1:1
        elseif d < dim
            return 1:size(coefs, d)
        else
            return eqs[d]:(eqs[d] + sizes[d] - 1)
        end
    end)

    # the ratios of every line that holds no extrapolated values
    ratios = Dict{CartesianIndex{N},Tuple{Float32,Float32}}()
    if tested
        test = CI.DetectTest(kernels[dim], T)
        depth = min(n, CI._detect_depth(kernels[dim], eqs[dim]))
        for line in lines
            parents, _ = reference_parents(line, dim, sizes, eqs, bc, kernels)
            if parents == CartesianIndices(ntuple(d -> line[d]:line[d], Val(N)))
                ratios[line] = reference_ratios(coefs, j -> position(line, j), test, depth,
                                                right)
            end
        end
    end

    for line in lines
        line_matrix = matrix
        if tested
            # the least favourable of the data lines decides
            parents, amplification = reference_parents(line, dim, sizes, eqs, bc, kernels)
            noise_ratio = amplification * maximum(parent -> ratios[parent][1], parents)
            quadratic_ratio = maximum(parent -> ratios[parent][2], parents)
            line_matrix = CI._rule_matrix(CI._choose_rule(noise_ratio, quadratic_ratio),
                                          matrix)
        end
        for g in 1:num_ghost
            coefs[position(line, 1 - g)] = CI._compensated_row_dot(
                line_matrix, g, j -> coefs[position(line, j)], size(line_matrix, 2), T)
        end
    end
    return nothing
end

# The coefficient array with every ghost point formed one line at a time: the reference,
# written for reading and not for speed
function per_line_test_coefs(data::Array{T,N}, eqs, bc, kernels) where {T,N}
    sizes = size(data)
    coefs = zeros(T, ntuple(d -> sizes[d] + 2 * (eqs[d] - 1), Val(N)))
    coefs[ntuple(d -> eqs[d]:(eqs[d] + sizes[d] - 1), Val(N))...] = data
    for dim in 1:N
        if eqs[dim] == 1
            continue
        elseif bc[dim] == (:periodic, :periodic)
            ConvolutionInterpolations.fill_ghost_points_periodic!(
                coefs, dim, eqs[dim], sizes[dim], sizes[dim] - 1)
        else
            reference_side!(coefs, dim, false, sizes, eqs, bc, kernels)
            reference_side!(coefs, dim, true, sizes, eqs, bc, kernels)
        end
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
    return blocked, per_line_test_coefs(data, eqs, bc, kernels)
end

@testset "blocked ghost points" begin
    detect = (:detect, :detect)
    kinds = (:smooth, :weak, :mixed, :noisy)

    @testset "all three rules occur" begin
        println("    - :detect uses each of its three rules in the test data...")
        sizes = (30, 71, 25)
        kernels = (:b5, :b5, :b5)
        linear = (:linear, :linear)
        quadratic = (:quadratic, :quadratic)
        for kind in (:weak, :mixed)
            coefs, _ = blocked_and_per_line(Float64, sizes, kernels,
                                            (detect, detect, detect), kind)
            coefs_linear, _ = blocked_and_per_line(Float64, sizes, kernels,
                                                   (linear, linear, linear), kind)
            coefs_quadratic, _ = blocked_and_per_line(
                Float64, sizes, kernels, (quadratic, quadratic, quadratic), kind)
            num_ghost = div(size(coefs, 1) - sizes[1], 2)
            # the first ghost point of every line along dimension 1 through the data
            lines = (num_ghost, (num_ghost + 1):(num_ghost + sizes[2]),
                     (num_ghost + 1):(num_ghost + sizes[3]))
            num_linear = count(coefs[lines...] .== coefs_linear[lines...])
            num_quadratic = count(coefs[lines...] .== coefs_quadratic[lines...])
            @test num_linear > 0
            @test num_quadratic > 0
            @test num_linear + num_quadratic < sizes[2] * sizes[3]
        end
    end

    @testset "every kernel" begin
        println("    - every kernel in 3D, blocks full and partly filled...")
        for kernel in (:a3, :a4, :a5, :a7, :b5, :b7, :b9, :b11, :b13, :c7, :c9, :c13),
            kind in kinds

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
        for sizes in ((3, 3), (5, 20), (20, 5), (8, 8), (9, 7)),
            rule in (detect, poly)

            blocked, per_line = blocked_and_per_line(
                Float64, sizes, (:b7, :b5), (rule, rule), :smooth)
            @test blocked == per_line
        end
        # every number of values up to those that :c13 needs, next to a longer axis
        for n in 3:16, kind in (:smooth, :noisy)
            blocked, per_line = blocked_and_per_line(
                Float64, (n, 17, n), (:c13, :b5, :c9), (detect, detect, detect), kind)
            @test blocked == per_line
        end
    end
end