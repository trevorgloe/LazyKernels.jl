module LazyKernels
using KernelAbstractions
using LinearAlgebra
using KernelAbstractions

include("KernelOperator.jl")
include("ExecutionPlan.jl")

# use simple encompassing abstract type to handle kernel matrices and approximate inverses (for preconditioning)
abstract type AbstractLazyKernel{T} <: AbstractMatrix{T} end

include("Preconditioners.jl")

struct LazyKernelMatrix{T, Ke, P <: AbstractExecutionPlan} <: AbstractLazyKernel{T}
    X::AbstractArray{T} # X points
    Y::AbstractArray{T} # Y points
    Ker::Ke
    Plan::P
end

Base.size(K::AbstractLazyKernel) = (size(K.X, 1), size(K.Y, 1))

# this mul! function essentially just routes the multiplication execution to the execution plan stored inside the LazyKernelMatrix object
function LinearAlgebra.mul!(y::AbstractVector, K::AbstractLazyKernel, v::AbstractVector)
    # check dimensions
    if (size(K, 2) != length(v)) || (size(K, 1) != length(y))
        throw(ArgumentError("Matrix-vector size missmatch. LazyKernelMatrix is $(size(K, 1)) x $(size(K, 2)), input vector is length $(length(v)), output vector is length $(length(y))"))
    end

    # check for backend mismatch
    if isa(K, SymmetricLazyKernelMatrix)
        # don't need to check X and Y, because there is no Y
        if get_backend(K.X) != K.Plan.backend
            throw(ArgumentError("Backends do not match. X is on $(get_backend(K.X)) and the LazyKernelMatrix object has backend specified as $(K.Plan.backend)"))
        end
    else
        if (get_backend(K.X) != K.Plan.backend) || (get_backend(K.Y) != K.Plan.backend)
            throw(ArgumentError("Backends do not match. X is on $(get_backend(K.X)), Y is on $(get_backend(K.Y)), and the LazyKernelMatrix object has backend specified as $(K.Plan.backend)"))
        end
    end
    if (get_backend(v) != K.Plan.backend)
        throw(ArgumentError("input vector is not on the same device as is specified by LazyKernelMatrix"))
    end
    if (get_backend(y) != K.Plan.backend)
        throw(ArgumentError("output vector is not on the same device as is specified by LazyKernelMatrix"))
    end

    if isa(K, SymmetricLazyKernelMatrix)
        # to reuse the same apply call, call it with X in both arguments
        apply!(K.Plan, K.Ker, K.X, K.X, y, v)
    else
        apply!(K.Plan, K.Ker, K.X, K.Y, y, v)
    end
    return y
end


# create a Jacobi preconditioner object from a standard LazyKernel object
function GetJacobiPrecond(K::LazyKernelMatrix)
    # create a Jacobi execution plan with the same backend and work size
    jplan = JacobiExecutionPlan(K.Plan.backend, K.Plan.workgroup_n)
    J = JacobiPrecond(K.Ker, K.X, K.Y, jplan)
    return J
end

# Symmetric variant (so the left and right vectors come from the same source)
struct SymmetricLazyKernelMatrix{T, Ke, P <: AbstractExecutionPlan} <: AbstractLazyKernel{T}
    X::AbstractArray{T} # X points
    Ker::Ke
    Plan::P
end

# overload the size function so that it just returns X's size
Base.size(K::SymmetricLazyKernelMatrix) = (size(K.X, 1), size(K.X, 1))

# Function to create/allocate a dense matrix from LazyKernelMatrix
# WARNING: Expansive for very large kernel matrices
function Base.Matrix(K::AbstractLazyKernel)
    out = Matrix{eltype(K.X)}(undef, size(K, 1), size(K, 2))
    if typeof(K.Plan.backend) == CPU
        # no need to allocate X and Y, everything can just happen on the CPU
        for i in 1:size(K, 1), j in 1:size(K, 2)
            out[i, j] = K.Ker(K.X, K.Y, i, j)
        end
    else
        # need to allocate X and Y
        X = Array(K.X)
        Y = Array(K.Y)
        for i in 1:size(K, 1), j in 1:size(K, 2)
            out[i, j] = K.Ker(X, Y, i, j)
        end
    end
    return out
end
# symmetric variant
function Base.Matrix(K::SymmetricLazyKernelMatrix)
    out = Matrix{eltype(K.X)}(undef, size(K, 1), size(K, 2))
    if typeof(K.Plan.backend) == CPU
        # no need to allocate X and Y, everything can just happen on the CPU
        for i in 1:size(K, 1), j in 1:size(K, 2)
            out[i, j] = K.Ker(K.X, K.X, i, j)
        end
    else
        # need to allocate X and Y
        X = Array(K.X)
        for i in 1:size(K, 1), j in 1:size(K, 2)
            out[i, j] = K.Ker(X, X, i, j)
        end
    end
    return Symmetric(out) # add symmetric wrapper to output matrix
end

Base.Array(K::AbstractLazyKernel) = Array(Matrix(K)) # overload array constructor

## Views - implemented as a submatrix object, that points to the original data
struct LazySubKerMatrix{T, Ke, P <: AbstractExecutionPlan} <: AbstractLazyKernel{T}
    X::AbstractArray{T} # X points (should alias to the original kernel)
    Y::AbstractArray{T} # Y points (should alias to the original kernel)
    Ker::Ke # should point to the same original kernel operator
    Plan::P
    I::AbstractVector{Int} # row indices
    J::AbstractVector{Int} # col indices
end

# overload the size function so that it is based off the sub-indices
Base.size(K::LazySubKerMatrix) = (length(K.I), length(K.J))

# overload the multiplication function for sub matrix with views
function LinearAlgebra.mul!(y::AbstractVector, K::LazySubKerMatrix, v::AbstractVector)
    # check dimensions
    if (size(K, 2) != length(v)) || (size(K, 1) != length(y)) # this size operator should work correctly for the view
        throw(ArgumentError("Matrix-vector size missmatch. LazyKernelMatrix is $(size(K, 1)) x $(size(K, 2)), input vector is length $(length(v)), output vector is length $(length(y))"))
    end

    # check for backend mismatch
    if isa(K, SymmetricLazyKernelMatrix)
        # don't need to check X and Y, because there is no Y
        if get_backend(K.X) != K.Plan.backend
            throw(ArgumentError("Backends do not match. X is on $(get_backend(K.X)) and the LazyKernelMatrix object has backend specified as $(K.Plan.backend)"))
        end
    else
        if (get_backend(K.X) != K.Plan.backend) || (get_backend(K.Y) != K.Plan.backend)
            throw(ArgumentError("Backends do not match. X is on $(get_backend(K.X)), Y is on $(get_backend(K.Y)), and the LazyKernelMatrix object has backend specified as $(K.Plan.backend)"))
        end
    end
    if (get_backend(v) != K.Plan.backend)
        throw(ArgumentError("input vector is not on the same device as is specified by LazyKernelMatrix"))
    end
    if (get_backend(y) != K.Plan.backend)
        throw(ArgumentError("output vector is not on the same device as is specified by LazyKernelMatrix"))
    end

    apply!(K.Plan, K.Ker, view(K.X, K.I, :), view(K.Y, K.J, :), y, v) # send views to apply function
    return y
end

function Base.view(K::LazyKernelMatrix, I::AbstractVector{Int}, J::AbstractVector{Int})
    return LazySubKerMatrix(K.X, K.Y, K.Ker, K.Plan, I, J)
end

export LazyKernelMatrix
export apply!
export KernelOperator, DirectExecutionPlan, BlockedExecutionPlan
export JacobiPrecond, JacobiExecutionPlan, GetJacobiPrecond
export SymmetricLazyKernelMatrix
export LazySubKerMatrix
end
