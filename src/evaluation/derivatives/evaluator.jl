# evaluator.jl - derivativeevaluator construction and setup

"""
    _is_numeric_vector(col) -> Bool

Check if a column is a numeric vector that can be converted to Float64.
"""
_is_numeric_vector(col::AbstractVector) = eltype(col) <: Number

"""
    derivativeevaluator(backend, compiled, data, vars) -> FDEvaluator|ADEvaluator
    derivativeevaluator(backend, compiled, data) -> FDEvaluator|ADEvaluator

Build a reusable automatic differentiation evaluator for computing Jacobians and marginal effects.

Constructs a specialized evaluator that computes derivatives of model matrix rows with
respect to continuous variables using ForwardDiff.jl. Supports both dual-number automatic
differentiation and finite differences with backend selection for optimal performance.

# Arguments
- `backend::Symbol`: Backend selection (`:ad` for automatic differentiation, `:fd` for finite differences)
- `compiled::UnifiedCompiled`: Result of `compile_formula(model, data)`
- `data::NamedTuple`: Column-table data (from `Tables.columntable(df)`)
- `vars::Vector{Symbol}`: Continuous variables to differentiate with respect to
  - **Restriction**: Must be continuous predictors (Float64, Int64, Int32, Int)
  - **Categorical variables**: Not supported; use scenario system for categorical profiles
  - **Validation**: Function validates variable types and provides clear error messages

# Returns
- `FDEvaluator{...}` or `ADEvaluator{...}`: Specialized evaluator with preallocated buffers
  - **FDEvaluator**: Finite differences backend with only FD infrastructure (6 type parameters)
  - **ADEvaluator**: Automatic differentiation backend with only AD infrastructure (9 type parameters)
  - Contains type-specialized closures and configurations for optimal performance
  - Reusable across multiple row evaluations and derivative computations

# Performance Characteristics
- **Construction**: One-time cost proportional to number of variables
- **AD backend**: Zero bytes allocated per call
- **FD backend**: Zero bytes allocated (finite differences)
- **Specialization**: Type-stable evaluation with concrete closures and configurations
- **Validation**: Tested across diverse formula types and variable combinations

# Variable Type Handling
- **All numeric types**: Automatically converted to Float64 for differentiation (Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64)
- **Type validation**: Rejects non-numeric variables with informative error messages
- **Memory optimization**: Conversion overhead incurred once during construction

# Example
```julia
using FormulaCompiler, GLM

# Setup model with diverse variable types
df = DataFrame(
    y = randn(1000),
    x = randn(1000),                    # Float64
    age = rand(Int16(18):Int16(80), 1000),  # Int16
    score = rand(UInt8(0):UInt8(100), 1000), # UInt8
    group = rand([\"A\", \"B\"], 1000)
)
model = lm(@formula(y ~ x * group + age + score), df)
data = Tables.columntable(df)
compiled = compile_formula(model, data)

# Build derivative evaluator for continuous variables
vars = [:x, :age, :score]  # Mix of Float64, Int16, and UInt8
de = derivativeevaluator(:ad, compiled, data, vars)  # Automatic differentiation backend

# Jacobian computation
J = Matrix{Float64}(undef, length(compiled), length(vars))
derivative_modelrow!(J, de, 1)  # J[i,j] = ∂X[i]/∂vars[j]

# Marginal effects on linear predictor η = Xβ: g_eta = J'β
using LinearAlgebra: mul!
β = coef(model)
g_eta = Vector{Float64}(undef, length(vars))
mul!(g_eta, J', β)  # g_eta[j] = ∂η/∂vars[j]; zero allocations
# (Averaged effects with standard errors: Margins.jl `population_margins`)
```

# Method Overloads
```julia
# Primary version with explicit backend and variables
de = derivativeevaluator(:ad, compiled, data, [:x, :z])  # Automatic differentiation
de = derivativeevaluator(:fd, compiled, data, [:x, :z])  # Finite differences

# All continuous variables (convenience)
de = derivativeevaluator(:ad, compiled, data)  # Uses all continuous vars with AD
de = derivativeevaluator(:fd, compiled, data)  # Uses all continuous vars with FD
```

# Use Cases
- **Marginal effects computation**: Economic and policy analysis
- **Sensitivity analysis**: Parameter robustness assessment
- **Gradient-based optimization**: Custom model fitting and inference
- **Bootstrap inference**: Repeated derivative computation across samples

# Error Handling
Provides clear validation with specific guidance:
```julia
# This will error with helpful message:
de = derivativeevaluator(compiled, data, [:x, :group])
# Error: Non-continuous/categorical vars: [:group]. Use scenario system for categorical profiles.
```

See also: [`derivative_modelrow!`](@ref), [`continuous_variables`](@ref)
"""
function derivativeevaluator(
    backend::Symbol, compiled, data, vars::Vector{Symbol}
)
    if backend === :fd
        return derivativeevaluator_fd(compiled, data, vars)
    elseif backend === :ad
        return derivativeevaluator_ad(compiled, data, vars)
    else
        throw(ArgumentError("Unknown backend: $backend. Use :fd or :ad"))
    end
end

# Convenience version: all continuous variables
function derivativeevaluator(backend::Symbol, compiled, data)
    vars = continuous_variables(compiled, data)
    return derivativeevaluator(backend, compiled, data, vars)
end


# Backend-specialized constructor functions

"""
    derivativeevaluator_fd(compiled, data, vars) -> FDEvaluator

Create a finite differences specialized FDEvaluator using Float64 counterfactual vectors.

Returns a concrete FDEvaluator with only FD infrastructure, no field pollution from AD.
Uses NumericCounterfactualVector{Float64} for type-stable counterfactual operations.
"""
function derivativeevaluator_fd(
    compiled::UnifiedCompiled{T, Ops, S, O},
    data::NamedTuple,
    vars::Vector{Symbol}
) where {T, Ops, S, O}
    # Validate continuous variables
    allowed = continuous_variables(compiled, data)
    bad = [v for v in vars if !(v in allowed)]
    if !isempty(bad)
        throw(ArgumentError("derivativeevaluator_fd only supports continuous variables. Non-continuous vars: $(bad)"))
    end

    # Build Float64 counterfactual system only
    data_counterfactual, counterfactuals = build_counterfactual_data(data, vars, 1, Float64)

    # Direct field construction - no complex type parameters needed
    return FDEvaluator(
        compiled,                                              # compiled_base
        data,                                                  # base_data
        vars,                                                  # vars
        counterfactuals,                                       # counterfactuals
        data_counterfactual,                                   # data_counterfactual
        Vector{Float64}(undef, length(compiled)),              # y_plus
        Vector{Float64}(undef, length(compiled)),              # yminus
        Vector{Float64}(undef, length(vars)),                  # xbase
        Matrix{Float64}(undef, length(compiled), length(vars)), # jacobian_buffer
        Vector{Float64}(undef, length(compiled)),              # xrow_buffer
        1                                                      # row
    )
end

"""
    derivativeevaluator_ad(compiled, data, vars) -> ADEvaluator

Create an automatic differentiation specialized ADEvaluator using Dual counterfactual vectors.

Returns a concrete ADEvaluator with only AD infrastructure, no field pollution from FD.
Uses NumericCounterfactualVector{Dual{...}} for type-stable dual number operations.
"""
function derivativeevaluator_ad(
    compiled::UnifiedCompiled{T, Ops, S, O},
    data::NamedTuple,
    vars::Vector{Symbol}
) where {T, Ops, S, O}
    # Validate continuous variables
    allowed = continuous_variables(compiled, data)
    bad = [v for v in vars if !(v in allowed)]
    if !isempty(bad)
        throw(ArgumentError("derivativeevaluator_ad only supports continuous variables. Non-continuous vars: $(bad)"))
    end

    nvars = length(vars)

    # Build type parameters upfront
    UB = typeof(compiled)
    OpsT = UB.parameters[2]
    ST = UB.parameters[3]
    OT = UB.parameters[4]
    NTBaseType = typeof(data)

    chunk_len = _ad_chunksize(nvars)
    DualT = ForwardDiff.Dual{FC_AD_TAG, Float64, chunk_len}

    data_counterfactual, counterfactuals = build_counterfactual_data(data, vars, 1, DualT)
    compiled_dual = UnifiedCompiled{DualT, OpsT, ST, OT}(compiled.ops)

    dual_output = Vector{DualT}(undef, length(compiled))
    jacobian_buffer = Matrix{Float64}(undef, length(compiled), length(vars))
    xrow_buffer = Vector{Float64}(undef, length(compiled))
    beta_buf = Vector{Float64}(undef, length(compiled))
    beta_ref = Ref{Vector{Float64}}(beta_buf)


    CFType = typeof(counterfactuals)
    NTMergedType = typeof(data_counterfactual)

    core = ADEvaluatorCore{DualT, OpsT, ST, OT, NTBaseType, NTMergedType, chunk_len, CFType}(
        compiled,
        compiled_dual,
        data,
        vars,
        counterfactuals,
        data_counterfactual,
        dual_output,
        jacobian_buffer,
        xrow_buffer,
        1,
        beta_ref,
        beta_buf
    )

    input_vec = Vector{Float64}(undef, nvars)
    # The counterfactual vectors already hold each column as a Vector{Float64} (the column itself
    # when it is one, else a converted copy); share it instead of converting a second time.
    var_columns = ntuple(i -> counterfactuals[i].base::Vector{Float64}, nvars)
    g = DerivClosure(core)
    cfg = FCJacobianConfig(FC_AD_TAG, Float64, Val(chunk_len), nvars)
    ctx = JacobianContext(g, cfg, input_vec, var_columns)

    return ADEvaluator(core, ctx)
end

"""
    derivative_modelrow(de::AbstractDerivativeEvaluator, row::Int) -> Matrix{Float64}

Allocating convenience form of [`derivative_modelrow!`](@ref): returns the Jacobian
`J[i, j] = ∂X[i]/∂vars[j]` of the model row at `row` as a new `length(de) × length(de.vars)`
matrix. Use `derivative_modelrow!` with a preallocated matrix in loops.
"""
function derivative_modelrow(de::AbstractDerivativeEvaluator, row::Int)
    J = Matrix{Float64}(undef, length(de), length(de.vars))
    return derivative_modelrow!(J, de, row)
end

"""
    derivative_modelrow!(J, x, de::AbstractDerivativeEvaluator, row) -> J

Like `derivative_modelrow!(J, de, row)`, and also write the model row Xᵢ itself into `x`
(length `length(de)`). Callers that need both, e.g. response-scale marginal effects whose
parameter gradients involve Xᵢ, avoid a second formula evaluation: the AD backend reads Xᵢ
from the values of the dual numbers it already computed; the FD backend evaluates the row
once.
"""
function derivative_modelrow!(J::AbstractMatrix{Float64}, x::AbstractVector{Float64},
                              de::ADEvaluator, row::Int)
    length(x) == length(de) || throw(DimensionMismatch(
        "model-row buffer has length $(length(x)), expected $(length(de))"))
    derivative_modelrow!(J, de, row)
    ydual = de.core.dual_output             # last dual evaluation; values are Xᵢ in every chunk
    @inbounds for i in eachindex(x)
        x[i] = ForwardDiff.value(ydual[i])
    end
    return J
end

function derivative_modelrow!(J::AbstractMatrix{Float64}, x::AbstractVector{Float64},
                              de::FDEvaluator, row::Int)
    length(x) == length(de) || throw(DimensionMismatch(
        "model-row buffer has length $(length(x)), expected $(length(de))"))
    derivative_modelrow!(J, de, row)
    de.compiled_base(x, de.base_data, row)
    return J
end
