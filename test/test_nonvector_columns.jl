# Columns that are not a `Vector`: views, ranges, BitVectors, and any other wrapper (CSV.jl returns
# SentinelArrays.ChainedVector columns when it parses with several threads). The :ad backend gave
# zero Jacobian columns for them, with no error, in 1.5.0.

using Test, FormulaCompiler, DataFrames, CategoricalArrays, GLM, Tables, Random

struct WrappedVector{T, V<:AbstractVector{T}} <: AbstractVector{T}
    parent::V
end
Base.size(v::WrappedVector) = size(v.parent)
Base.getindex(v::WrappedVector, i::Int) = v.parent[i]

@testset "Columns that are not a Vector" begin
    Random.seed!(3); n = 60
    df = DataFrame(x = randn(n), f = Float32.(randn(n)), k = rand(1:9, n), r = collect(1.0:n), b = rand(Bool, n),
                   g = categorical(rand(["u", "v", "w"], n); levels=["w", "u", "v"]))
    df.y = randn(n)
    m = lm(@formula(y ~ x * f + k^2 + log(r) + x & g + x * b), df)
    data = Tables.columntable(df)
    view_all = map(c -> view(c, 1:n), data)
    wrapped = map(c -> c isa CategoricalArray ? c : WrappedVector(c), data)
    mixed = merge(data, (x = view(df.x, 1:n), r = 1.0:n, b = BitVector(df.b)))
    vars = [:f, :k, :r, :x]

    @testset "$name" for (name, d) in ("views" => view_all, "wrapped" => wrapped, "mixed" => mixed)
        for backend in (:ad, :fd)
            de0 = derivativeevaluator(backend, compile_formula(m, data), data, vars)
            de = derivativeevaluator(backend, compile_formula(m, d), d, vars)
            for row in (1, 7, n)
                J = derivative_modelrow(de, row)
                @test J ≈ derivative_modelrow(de0, row)
                @test all(j -> any(!iszero, view(J, :, j)), eachindex(vars))
            end
        end
        ce0 = contrastevaluator(compile_formula(m, data), data, [:g, :b, :k])
        ce = contrastevaluator(compile_formula(m, d), d, [:g, :b, :k])
        a = zeros(length(ce)); a0 = similar(a)
        for (v, from, to) in ((:g, "w", "v"), (:b, false, true), (:k, 2, 5)), row in (1, n)
            @test contrast_modelrow!(a, ce, row, v, from, to) ≈ contrast_modelrow!(a0, ce0, row, v, from, to)
        end
    end

    # A Vector{Float64} column is shared, not copied; any other column is converted once
    de = derivativeevaluator(:ad, compile_formula(m, data), data, vars)
    @test de.core.counterfactuals[4].base === df.x
    @test de.ctx.var_columns[4] === df.x
    @test de.ctx.var_columns[2] === de.core.counterfactuals[2].base

    # A dual number is never stored as its value only
    cv = FormulaCompiler.TypedCounterfactualVector{Float64, typeof(view(df.x, 1:n))}(view(df.x, 1:n), 1, 0.0)
    @test_throws MethodError FormulaCompiler.update_counterfactual_replacement!(
        cv, FormulaCompiler.ForwardDiff.Dual(1.0, 1.0))
end
