# counterfactual_vectors.jl - Type-stable counterfactual vector system

"""
Counterfactual Vector System

This file implements a type-stable counterfactual vector system for efficient statistical analysis.
Provides type-stable counterfactual vectors with concrete typed variants.

Counterfactual vectors provide efficient single-row variable substitution for statistical
formula evaluation without data copying, enabling counterfactual analysis, sensitivity testing,
and marginal effects computation.
"""

using CategoricalArrays

# Abstract type hierarchy and concrete implementations

"""
    CounterfactualVector{T} <: AbstractVector{T}

Abstract supertype for all typed counterfactual vectors.

Counterfactual vectors provide efficient single-row variable substitution for statistical
formula evaluation without data copying. Used for counterfactual analysis, sensitivity testing,
and marginal effects computation.

Provides single-row substitution for statistical analysis.

All subtypes must implement:
- `base::AbstractVector{T}`: Original data column
- `row::Int`: Row index to override
- `replacement::T`: Replacement value for the specified row
"""
abstract type CounterfactualVector{T} <: AbstractVector{T} end

# Common interface for all CounterfactualVector subtypes
@inline Base.@propagate_inbounds Base.getindex(v::CounterfactualVector, i::Int) = (i == v.row ? v.replacement : v.base[i])
Base.size(v::CounterfactualVector) = size(v.base)
Base.length(v::CounterfactualVector) = length(v.base)
Base.IndexStyle(::Type{<:CounterfactualVector}) = IndexLinear()
Base.eltype(::Type{CounterfactualVector{T}}) where {T} = T

"""
    BoolCounterfactualVector <: CounterfactualVector{Bool}

Type-stable counterfactual vector for Boolean variables.

Provides efficient single-row substitution for boolean data without copying the
entire column. Used for binary contrast evaluation and boolean variable scenarios.

# Fields
- `base::Vector{Bool}`: Original boolean data
- `row::Int`: Row index to override (1-based)
- `replacement::Bool`: Boolean value to substitute

# Example
```julia
data = [true, false, true, false]
cf_vec = BoolCounterfactualVector(data, 2, true)

cf_vec[1]  # → true (original)
cf_vec[2]  # → true (counterfactual)
cf_vec[3]  # → true (original)
cf_vec[4]  # → false (original)
```
"""
mutable struct BoolCounterfactualVector <: CounterfactualVector{Bool}
    base::Vector{Bool}
    row::Int
    replacement::Bool
end

"""
    NumericCounterfactualVector{T<:Real, B<:Real} <: CounterfactualVector{T}

Type-stable counterfactual vector for numeric variables.

Provides efficient single-row substitution for numeric data with concrete element
type T. Supports any Real number type with consistent performance characteristics.

# Type Parameters
- `T<:Real`: Element type (Int64, Float64, Float32, ForwardDiff.Dual, etc.)
- `B<:Real`: Storage type of `base`. Usually `B == T`. The AD backend uses `T = Dual`
  with `B = Float64`, so the original column is shared instead of copied into a Dual
  array (which would cost (chunk + 1) × 8 bytes per row per variable); elements are
  converted to `T` when read.

# Fields
- `base::Vector{B}`: Original numeric data
- `row::Int`: Row index to override (1-based)
- `replacement::T`: Numeric value to substitute

# Example
```julia
data = [1.0, 2.0, 3.0, 4.0]
cf_vec = NumericCounterfactualVector{Float64}(data, 3, 99.0)

cf_vec[1]  # → 1.0 (original)
cf_vec[2]  # → 2.0 (original)
cf_vec[3]  # → 99.0 (counterfactual)
cf_vec[4]  # → 4.0 (original)
```
"""
mutable struct NumericCounterfactualVector{T<:Real, B<:Real} <: CounterfactualVector{T}
    base::Vector{B}
    row::Int
    replacement::T
end

# One-parameter constructor: stores `base` as Vector{T} (converting if needed)
NumericCounterfactualVector{T}(base::AbstractVector, row::Int, replacement) where {T<:Real} =
    NumericCounterfactualVector{T, T}(convert(Vector{T}, base), row, convert(T, replacement))

# Parameter-free constructor: element type from `base`, as before the storage parameter existed
NumericCounterfactualVector(base::Vector{T}, row::Int, replacement) where {T<:Real} =
    NumericCounterfactualVector{T, T}(base, row, convert(T, replacement))

# Rows other than the counterfactual row are read from `base` and converted to T
# (a no-op when B == T), keeping getindex type-stable.
@inline Base.@propagate_inbounds Base.getindex(v::NumericCounterfactualVector{T}, i::Int) where {T} =
    (i == v.row ? v.replacement : convert(T, v.base[i]))

"""
    CategoricalCounterfactualVector{T,R} <: CounterfactualVector{R}

Type-stable counterfactual vector for categorical variables.

Substitutes one row of a CategoricalArray. Elements are the pool's reference codes (type `R`),
not `CategoricalValue`s, so indexing does not allocate; levels are resolved against the pool of
`base`.

# Type Parameters
- `T`: Level type (String, Symbol, Int, etc.)
- `R`: Reference type (UInt8, UInt16, UInt32)

# Fields
- `base::CategoricalArray{T,1,R}`: Original categorical data
- `row::Int`: Row index to override (1-based)
- `replacement::R`: reference code of the substituted level (the constructor also accepts a
  `CategoricalValue{T,R}` and stores its code)

# Example
```julia
using CategoricalArrays
data = categorical(["A", "B", "A", "B"])
level_B = data[2]  # the CategoricalValue "B"
cf_vec = CategoricalCounterfactualVector{String,UInt32}(data, 1, level_B)

cf_vec[1]  # → 0x00000002, the code of "B" (counterfactual)
cf_vec[3]  # → 0x00000001, the code of "A" (original)
```
"""
mutable struct CategoricalCounterfactualVector{T,R} <: CounterfactualVector{R}
    base::CategoricalArray{T,1,R}
    row::Int
    replacement::R  # Store reference index (UInt32) instead of CategoricalValue
end

# Constructor that accepts CategoricalValue and extracts the reference index
function CategoricalCounterfactualVector{T,R}(base::CategoricalArray{T,1,R}, row::Int, replacement::CategoricalValue{T,R}) where {T,R}
    # Extract the reference index from the CategoricalValue (zero allocations)
    ref_idx = CategoricalArrays.refcode(replacement)
    CategoricalCounterfactualVector{T,R}(base, row, ref_idx)
end

# Generic constructor that infers types from arguments
function CategoricalCounterfactualVector(base::CategoricalArray{T,1,R}, row::Int, replacement::CategoricalValue{T,R}) where {T,R}
    CategoricalCounterfactualVector{T,R}(base, row, replacement)
end

# Specialized getindex for CategoricalCounterfactualVector - returns reference index for zero allocations
# Formula execution converts to Float64, so we return R (UInt32) which converts without allocation
@inline Base.@propagate_inbounds function Base.getindex(v::CategoricalCounterfactualVector{T,R}, i::Int) where {T,R}
    @inbounds return i == v.row ? v.replacement : v.base.refs[i]
end

# ContrastOp level resolution: getindex yields a raw ref code of `base`'s pool, so resolve it
# against that pool (an integer ref code is not a level value).
@inline contrast_row(idx::LevelIndex, column::CategoricalCounterfactualVector, row_idx::Int) =
    pool_ref_row(idx, CategoricalArrays.pool(column.base), column[row_idx])

# Update method for CategoricalCounterfactualVector - accepts CategoricalValue and extracts reference index
function update_counterfactual_replacement!(
    cv::CategoricalCounterfactualVector{T,R},
    replacement::CategoricalValue{T,R}
) where {T,R}
    cv.replacement = CategoricalArrays.refcode(replacement)
    return cv
end

# Update method for CategoricalCounterfactualVector - accepts reference index directly
# Used when replacement comes from level maps (which store ref indices for zero allocations)
function update_counterfactual_replacement!(
    cv::CategoricalCounterfactualVector{T,R},
    replacement::R
) where {T,R}
    cv.replacement = replacement
    return cv
end

"""
    TypedCounterfactualVector{T,V<:AbstractVector{T}} <: CounterfactualVector{T}

Generic type-stable counterfactual vector for other vector types.

Fallback implementation that works with any AbstractVector subtype while
preserving type stability. Used for vector types that don't have specialized
counterfactual vector implementations.

# Type Parameters
- `T`: Element type
- `V<:AbstractVector{T}`: Specific vector type

# Fields
- `base::V`: Original data vector
- `row::Int`: Row index to override (1-based)
- `replacement::T`: Value to substitute

# Example
```julia
using InlineStrings
data = InlineString15.(["short", "text", "here"])
cf_vec = TypedCounterfactualVector{InlineString15,typeof(data)}(data, 2, "REPLACED")

cf_vec[1]  # → "short" (original)
cf_vec[2]  # → "REPLACED" (counterfactual)
cf_vec[3]  # → "here" (original)
```
"""
mutable struct TypedCounterfactualVector{T,V<:AbstractVector{T}} <: CounterfactualVector{T}
    base::V
    row::Int
    replacement::T
end

"""
    CategoricalMixtureCounterfactualVector{T} <: CounterfactualVector{T}

Type-stable counterfactual vector for categorical mixture variables.

Provides efficient single-row substitution for categorical mixture data while
maintaining mixture specifications and supporting derivative computation.

# Type Parameters
- `T`: Mixture object type (CategoricalMixture, MixtureWithLevels, etc.)

# Fields
- `base::Vector{T}`: Original mixture data column
- `row::Int`: Row index to override (1-based)
- `replacement::T`: Mixture object to substitute

# Example
```julia
using FormulaCompiler

# Original mixture column
mixtures = [mix("A" => 0.3, "B" => 0.7), mix("A" => 0.3, "B" => 0.7)]
replacement_mix = mix("A" => 0.8, "B" => 0.2)

cf_vec = CategoricalMixtureCounterfactualVector(mixtures, 1, replacement_mix)

cf_vec[1]  # → mix("A" => 0.8, "B" => 0.2) (counterfactual)
cf_vec[2]  # → mix("A" => 0.3, "B" => 0.7) (original)
```

# Applications
- Single-row mixture perturbations for sensitivity analysis
- Derivative computation with respect to mixture weights
- Individual observation mixture effects
"""
mutable struct CategoricalMixtureCounterfactualVector{T} <: CounterfactualVector{T}
    base::Vector{T}
    row::Int
    replacement::T
end

# Type-stable construction functions

"""
    counterfactualvector(col::AbstractVector, row::Int) -> CounterfactualVector

Create an appropriate typed counterfactual vector for the given column type.

Dispatches on the column type to create the most efficient counterfactual vector
implementation. All returned counterfactual vectors are concrete subtypes of
CounterfactualVector{T} for type stability.

# Arguments
- `col::AbstractVector`: Data column to create counterfactual for
- `row::Int`: Initial row index (can be updated later)

# Returns
Appropriate CounterfactualVector subtype based on column type:
- `BoolCounterfactualVector` for `Vector{Bool}`
- `NumericCounterfactualVector{T}` for `Vector{T<:Real}`
- `CategoricalCounterfactualVector{T,R}` for `CategoricalArray{T,1,R}`
- `TypedCounterfactualVector{T,V}` for other `AbstractVector{T}` types

# Example
```julia
bool_col = [true, false, true]
bool_cf = counterfactualvector(bool_col, 1)  # BoolCounterfactualVector

float_col = [1.0, 2.0, 3.0]
numeric_cf = counterfactualvector(float_col, 1)  # NumericCounterfactualVector{Float64}

cat_col = categorical(["A", "B", "C"])
cat_cf = counterfactualvector(cat_col, 1)  # CategoricalCounterfactualVector{String,UInt32}
```
"""
function counterfactualvector end

# Step 2.1: Type Dispatch Constructor Functions
# Basic dispatch (preserves original types) - for general/contrast usage

counterfactualvector(col::Vector{Bool}, row::Int) = BoolCounterfactualVector(col, row, false)

counterfactualvector(col::Vector{T}, row::Int) where {T<:Real} = NumericCounterfactualVector{T}(col, row, zero(T))

counterfactualvector(col::CategoricalArray{T,1,R}, row::Int) where {T,R} =
    CategoricalCounterfactualVector{T,R}(col, row, R(1))  # Use first ref index (1) as default - zero allocations!

counterfactualvector(col::AbstractVector{T}, row::Int) where {T} =
    TypedCounterfactualVector{T,typeof(col)}(col, row, col[1])

# Categorical mixture dispatch
function counterfactualvector(col::Vector{T}, row::Int) where {T}
    # Check if T is a mixture type (has levels and weights fields)
    if hasfield(T, :levels) && hasfield(T, :weights)
        return CategoricalMixtureCounterfactualVector{T}(col, row, col[1])
    else
        return TypedCounterfactualVector{T,typeof(col)}(col, row, col[1])
    end
end

# Backend-specialized dispatch (for ADEvaluator type stability - FDEvaluator uses basic dispatch)
# Bool: Convert to Float64 for ContrastEvaluator (supports probabilistic contrasts)
# Categorical: Always backend-invariant (never change type)
counterfactualvector(col::Vector{Bool}, row::Int, ::Type{S}) where S<:AbstractFloat =
    NumericCounterfactualVector{S}(convert(Vector{S}, col), row, zero(S))

counterfactualvector(col::Vector{Bool}, row::Int, ::Type{S}) where S =
    BoolCounterfactualVector(col, row, false)

# Numeric types: convert for ADEvaluator type stability (uniform Dual types required)
counterfactualvector(col::Vector{T}, row::Int, ::Type{S}) where {T<:Union{AbstractFloat,Signed,Unsigned}, S<:Number} =
    NumericCounterfactualVector{S}(convert(Vector{S}, col), row, zero(S))

# AD backend: element type is a Dual, but store the column as Float64 and convert on read.
# Copying every differentiated column into a Dual array cost ~(chunk + 1) × 8 bytes per row
# per variable (≈1 GB for 21 variables at n = 500,000), and the evaluator only ever reads
# `replacement` at the active row. Storage is always Float64 (`convert` returns a Float64
# column itself, without copying) so the counterfactuals tuple stays homogeneous; mixing
# storage types would make the AD closure's runtime-indexed loop dispatch dynamically.
counterfactualvector(col::Vector{T}, row::Int, ::Type{S}) where {T<:Union{AbstractFloat,Signed,Unsigned}, S<:ForwardDiff.Dual} =
    NumericCounterfactualVector{S, Float64}(convert(Vector{Float64}, col), row, zero(S))

counterfactualvector(col::CategoricalArray{T,1,R}, row::Int, ::Type{S}) where {T,R,S} =
    CategoricalCounterfactualVector{T,R}(col, row, R(1))  # Use first ref index - zero allocations!

# Categorical mixture dispatch (backend-invariant - mixtures don't change type for AD)
function counterfactualvector(col::Vector{T}, row::Int, ::Type{S}) where {T,S}
    # Check if T is a mixture type (has levels and weights fields)
    if hasfield(T, :levels) && hasfield(T, :weights)
        return CategoricalMixtureCounterfactualVector{T}(col, row, col[1])
    else
        return TypedCounterfactualVector{T,typeof(col)}(col, row, col[1])
    end
end

# Generic fallback (backend-invariant)
counterfactualvector(col::AbstractVector{T}, row::Int, ::Type{S}) where {T,S} =
    TypedCounterfactualVector{T,typeof(col)}(col, row, col[1])

# Step 2.2: Generic Update Functions
# Generic functions that work with any CounterfactualVector subtype

function update_counterfactual_row!(cv::CounterfactualVector, new_row::Int)
    cv.row = new_row
    return cv
end

function update_counterfactual_replacement!(cv::CounterfactualVector{T}, replacement::T) where T
    cv.replacement = replacement
    return cv
end

# Generic Dual-to-Dual conversion for AD backend
# Handles ForwardDiff's tagged Dual types (Dual{Tag{...}}) vs our placeholder (Dual{Nothing})
# This enables the counterfactual system to accept arbitrary Dual tags from ForwardDiff.jacobian!
function update_counterfactual_replacement!(
    cv::NumericCounterfactualVector{D1},
    replacement::D2
) where {D1 <: ForwardDiff.Dual, D2 <: ForwardDiff.Dual}
    if D1 === D2
        cv.replacement = replacement
        return cv
    end

    # Tags differ – reconstruct using target Dual type
    v = ForwardDiff.value(replacement)
    p = ForwardDiff.partials(replacement)
    cv.replacement = D1(v, p)
    return cv
end

# There is deliberately no method that stores a Dual in a vector of plain numbers: keeping only
# its value would drop the derivative and give a zero Jacobian column without an error.

# Step 2.3: Backend-Specific Data Builder Functions

"""
    _materialize_column(col) -> AbstractVector

`col` in the concrete storage the counterfactual vectors are specialized for: a numeric or Bool
column that is not a `Vector` (a view, a range, a `BitVector`, the `ChainedVector` columns that
CSV.jl returns when it parses with several threads, an Arrow column) is copied to a `Vector`, and
a view or other wrapper of categorical values to a `CategoricalArray` with the same levels in the
same order. Any other column, `Vector` and `CategoricalArray` included, is returned as is.
"""
_materialize_column(col::Union{Vector, CategoricalArray, CounterfactualVector}) = col
function _materialize_column(col::AbstractVector{T}) where {T}
    T <: Real && return convert(Vector{T}, col)
    # `copy` keeps the pool (level order, unused levels); the CategoricalArray constructor sorts it
    nonmissingtype(T) <: CategoricalValue && return copy(col)
    return col
end
_materialize_column(col) = col

# `data` with the columns `vars` materialized (the same object when there is nothing to do)
function _materialize_columns(data::NamedTuple, vars)
    replaced = [v => _materialize_column(getproperty(data, v)) for v in vars]
    all(p -> last(p) === getproperty(data, first(p)), replaced) && return data
    return merge(data, NamedTuple(replaced))
end

# Basic builder function (preserves original types - for FDEvaluator, ContrastEvaluator, and general use)
function build_counterfactual_data(base::NamedTuple, vars::Vector{Symbol}, row::Int)
    counterfactual_vecs = map(vars) do var
        col = _materialize_column(getproperty(base, var))
        counterfactualvector(col, row)
    end

    # Create typed merged data
    pairs = [var => cv for (var, cv) in zip(vars, counterfactual_vecs)]
    data_counterfactual = merge(base, NamedTuple(pairs))

    return data_counterfactual, Tuple(counterfactual_vecs)
end

# Backend-specialized builder function (for ADEvaluator type stability)
function build_counterfactual_data(base::NamedTuple, vars::Vector{Symbol}, row::Int, ::Type{T}) where T
    counterfactual_vecs = map(vars) do var
        col = _materialize_column(getproperty(base, var))
        counterfactualvector(col, row, T)  # Converts numeric types to uniform T (e.g., Dual)
    end

    # Create NamedTuple from tuple of pairs for type stability
    pairs_tuple = ntuple(i -> vars[i] => counterfactual_vecs[i], length(vars))
    data_counterfactual = merge(base, NamedTuple(pairs_tuple))

    return data_counterfactual, Tuple(counterfactual_vecs)
end

# Step 2.4: Type-Safe Accessors
# Safe accessors for working with counterfactual tuples

# Zero-allocation tuple lookup - use @generated to force unrolling
@generated function get_counterfactual_for_var(counterfactuals::C, vars::V, var::Symbol) where {C<:Tuple, V<:Tuple}
    N = length(V.parameters)
    checks = Expr(:block)

    for i in 1:N
        push!(checks.args, quote
            if var === vars[$i]
                return counterfactuals[$i]
            end
        end)
    end

    push!(checks.args, :(error("Variable ", var, " not found in counterfactual vars")))

    return quote
        Base.@_inline_meta
        @inbounds $checks
    end
end

"""
    get_cf_for_var(evaluator, var) -> CounterfactualVector

Zero-allocation counterfactual vector lookup using NamedTuple compile-time indexing.

Uses NamedTuple's `getproperty` for compile-time constant index resolution, eliminating
the 32-byte allocation from runtime tuple search in `get_counterfactual_for_var`.

# Arguments
- `evaluator`: ContrastEvaluator with var_map::NamedTuple field
- `var::Symbol`: Variable name to look up

# Returns
Counterfactual vector for the specified variable with perfect type stability.

# Performance
- **Zero allocations** - compile-time index resolution
- **Type stable** - NamedTuple property access returns compile-time constant
- **Inlined** - typically optimizes to direct tuple indexing

# Example
```julia
evaluator = contrastevaluator(compiled, data, [:treatment, :age])
cf_vec = get_cf_for_var(evaluator, :treatment)  # 0 bytes, type-stable
```
"""
@inline function get_cf_for_var(evaluator, var::Symbol)
    idx = getproperty(evaluator.var_map, var)  # Compile-time constant via NamedTuple
    return evaluator.counterfactuals[idx]      # Type-stable indexing
end

# Version without categorical_level_maps (uses findfirst on base array - allocates)
function update_counterfactual_for_var!(counterfactuals::Tuple, vars::Tuple, var::Symbol,
                                       row::Int, replacement)
    cf_vec = get_counterfactual_for_var(counterfactuals, vars, var)
    update_counterfactual_row!(cf_vec, row)

    # Handle categorical value conversion
    if cf_vec isa CategoricalCounterfactualVector
        # Find an existing CategoricalValue with the desired level
        base_array = cf_vec.base
        matching_idx = findfirst(x -> string(x) == string(replacement), base_array)
        if matching_idx === nothing
            error("Level $replacement not found in categorical variable $var")
        end
        cat_val = base_array[matching_idx]
        update_counterfactual_replacement!(cf_vec, cat_val)
    else
        # Non-categorical variables (boolean, numeric) - handle type conversion
        if cf_vec isa NumericCounterfactualVector{T} where T
            # Convert replacement to the correct numeric type
            converted_replacement = convert(eltype(cf_vec), replacement)
            update_counterfactual_replacement!(cf_vec, converted_replacement)
        else
            # Direct replacement for other types (boolean, etc.)
            update_counterfactual_replacement!(cf_vec, replacement)
        end
    end

    return cf_vec
end

# Helper to find categorical level in level maps (zero allocations)
# Uses @generated function to unroll tuple search at compile time (like execute_ops)
@generated function _find_categorical_level(categorical_level_maps::T, var::Symbol, replacement) where T
    N = fieldcount(T)
    search_exprs = Expr[]

    for i in 1:N
        LMType = fieldtype(T, i)
        if LMType <: CategoricalLevelMap
            VarSym = LMType.parameters[1]
            LevelTupleType = LMType.parameters[2]
            n_levels = fieldcount(LevelTupleType)

            # Generate unrolled tuple iteration to avoid allocations
            level_search = Expr[]
            for j in 1:n_levels
                push!(level_search, quote
                    pair = lm.levels[$j]
                    if pair[1] == replacement
                        return pair[2]
                    end
                end)
            end

            push!(search_exprs, quote
                if var === $(QuoteNode(VarSym))
                    lm = categorical_level_maps[$i]
                    @inbounds begin
                        $(level_search...)
                    end
                    error("Level ", replacement, " not found in categorical variable ", var)
                end
            end)
        end
    end

    push!(search_exprs, :(error("No level mapping found for categorical variable ", var)))

    return quote
        $(search_exprs...)
    end
end

# Optimized version with pre-computed categorical level mappings (zero allocations)
@inline function update_counterfactual_for_var!(counterfactuals::Tuple, vars::Tuple, var::Symbol,
                                       row::Int, replacement, categorical_level_maps)
    # No type annotation on categorical_level_maps
    # Allows Julia to specialize for each specific tuple type
    cf_vec = get_counterfactual_for_var(counterfactuals, vars, var)
    update_counterfactual_row!(cf_vec, row)

    # Use pre-computed level mapping for categorical variables (zero allocations)
    if cf_vec isa CategoricalCounterfactualVector
        cat_val = _find_categorical_level(categorical_level_maps, var, replacement)
        update_counterfactual_replacement!(cf_vec, cat_val)
    else
        # Non-categorical variables (boolean, numeric, mixtures) - handle type conversion
        # IMPORTANT: Check BoolCounterfactualVector FIRST before NumericCounterfactualVector
        # to ensure type-stable dispatch (Bool <: Real, so order matters for method resolution)
        if cf_vec isa BoolCounterfactualVector
            # Boolean variables - direct replacement (no conversion needed)
            update_counterfactual_replacement!(cf_vec, replacement)
        elseif cf_vec isa NumericCounterfactualVector{T} where T
            # Numeric variables (Int, Float, etc.) - handle type conversion
            # Try direct assignment first (zero allocations when types match)
            if replacement isa eltype(cf_vec)
                # Types already match - direct assignment (0 bytes)
                update_counterfactual_replacement!(cf_vec, replacement)
            else
                # Types don't match - convert (may allocate)
                converted_replacement = convert(eltype(cf_vec), replacement)
                update_counterfactual_replacement!(cf_vec, converted_replacement)
            end
        elseif cf_vec isa CategoricalMixtureCounterfactualVector
            # Mixture variables - replacement should be another mixture object
            update_counterfactual_replacement!(cf_vec, replacement)
        else
            # Other types (TypedCounterfactualVector, etc.)
            update_counterfactual_replacement!(cf_vec, replacement)
        end
    end

    return cf_vec
end

"""
    update_counterfactual_for_var!(evaluator, var, row, replacement) -> Nothing

Zero-allocation counterfactual update using ContrastEvaluator's NamedTuple index map.

Uses `get_cf_for_var` for compile-time index resolution and multiple dispatch for
type-stable updates. This is the optimized version for ContrastEvaluator.

# Arguments
- `evaluator`: ContrastEvaluator with var_map, counterfactuals, and categorical_level_maps
- `var::Symbol`: Variable name to update
- `row::Int`: Row index to set
- `replacement`: New value for the counterfactual

# Performance
- **Zero allocations** - compile-time index + dispatch-based type handling
- **Type stable** - multiple dispatch eliminates runtime type checks

# Example
```julia
evaluator = contrastevaluator(compiled, data, [:treatment])
update_counterfactual_for_var!(evaluator, :treatment, 1, "Drug")  # 0 bytes
```
"""
@inline function update_counterfactual_for_var!(evaluator, var::Symbol, row::Int, replacement)
    # Use NamedTuple-based lookup for zero allocations
    cf_vec = get_cf_for_var(evaluator, var)
    update_counterfactual_row!(cf_vec, row)

    # Dispatch to type-specific update (no runtime isa checks!)
    _update_replacement!(cf_vec, replacement, evaluator.categorical_level_maps, var)

    return nothing
end

# Multiple dispatch versions - eliminates all runtime isa checks!
# Each method is specialized at compile time based on cf_vec type

"""
    reset_all_counterfactuals!(counterfactuals::Tuple)

Reset all counterfactuals to inactive state (row=0) with zero allocations.

Uses manual specialization for common tuple sizes to avoid dynamic dispatch.
Each tuple size gets its own method with unrolled updates.
"""
@inline function reset_all_counterfactuals!(counterfactuals::Tuple{T}) where T
    update_counterfactual_row!(counterfactuals[1], 0)
    nothing
end

@inline function reset_all_counterfactuals!(counterfactuals::Tuple{T1,T2}) where {T1,T2}
    update_counterfactual_row!(counterfactuals[1], 0)
    update_counterfactual_row!(counterfactuals[2], 0)
    nothing
end

@inline function reset_all_counterfactuals!(counterfactuals::Tuple{T1,T2,T3}) where {T1,T2,T3}
    update_counterfactual_row!(counterfactuals[1], 0)
    update_counterfactual_row!(counterfactuals[2], 0)
    update_counterfactual_row!(counterfactuals[3], 0)
    nothing
end

@inline function reset_all_counterfactuals!(counterfactuals::Tuple{T1,T2,T3,T4}) where {T1,T2,T3,T4}
    update_counterfactual_row!(counterfactuals[1], 0)
    update_counterfactual_row!(counterfactuals[2], 0)
    update_counterfactual_row!(counterfactuals[3], 0)
    update_counterfactual_row!(counterfactuals[4], 0)
    nothing
end

# Fallback for larger tuples - uses @generated to avoid allocations
@generated function reset_all_counterfactuals!(counterfactuals::Tuple)
    N = length(counterfactuals.parameters)
    exprs = [:(update_counterfactual_row!(counterfactuals[$i], 0)) for i in 1:N]
    quote
        $(exprs...)
        nothing
    end
end

@inline function _update_replacement!(cf_vec::CategoricalCounterfactualVector, replacement,
                                      categorical_level_maps, var::Symbol)
    # Categorical: use pre-computed level mapping (0 bytes)
    cat_val = _find_categorical_level(categorical_level_maps, var, replacement)
    update_counterfactual_replacement!(cf_vec, cat_val)
end

@inline function _update_replacement!(cf_vec::NumericCounterfactualVector{T}, replacement::T,
                                      categorical_level_maps, var::Symbol) where T
    # Numeric with matching types: direct assignment (0 bytes)
    update_counterfactual_replacement!(cf_vec, replacement)
end

@inline function _update_replacement!(cf_vec::NumericCounterfactualVector{T}, replacement,
                                      categorical_level_maps, var::Symbol) where T
    # Numeric with mismatched types: convert (may allocate)
    converted = convert(T, replacement)
    update_counterfactual_replacement!(cf_vec, converted)
end

@inline function _update_replacement!(cf_vec::BoolCounterfactualVector, replacement,
                                      categorical_level_maps, var::Symbol)
    # Boolean: direct replacement (0 bytes)
    update_counterfactual_replacement!(cf_vec, replacement)
end

@inline function _update_replacement!(cf_vec::CategoricalMixtureCounterfactualVector, replacement,
                                      categorical_level_maps, var::Symbol)
    # Mixture: direct replacement (0 bytes)
    update_counterfactual_replacement!(cf_vec, replacement)
end

@inline function _update_replacement!(cf_vec::CounterfactualVector, replacement,
                                      categorical_level_maps, var::Symbol)
    # Fallback for other types (0 bytes)
    update_counterfactual_replacement!(cf_vec, replacement)
end
