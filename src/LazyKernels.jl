module LazyKernels
using KernelAbstractions
using LinearAlgebra
using KernelAbstractions

include("KernelOperator.jl")
include("ExecutionPlan.jl")

# use simple encompassing abstract type to handle kernel matrices and approximate inverses (for preconditioning)
abstract type AbstractLazyKernel{T} <: AbstractMatrix{T} end

include("Preconditioners.jl")

struct LazyKernelMatrix{T,Ke,P<:AbstractExecutionPlan} <: AbstractLazyKernel{T}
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
        throw(ArgumentError("Matrix-vector size missmatch. LazyKernelMatrix is $(size(K,1)) x $(size(K,2)), input vector is length $(length(v)), output vector is length $(length(y))"))
    end

    # check for backend mismatch
    if (get_backend(K.X) != K.Plan.backend) || (get_backend(K.Y) != K.Plan.backend)
        throw(ArgumentError("Backends do not match. X is on $(get_backend(K.X)), Y is on $(get_backend(K.Y)), and the LazyKernelMatrix object has backend specified as $(K.Plan.backend)"))
    end
    if (get_backend(v) != K.Plan.backend)
        throw(ArgumentError("input vector is not on the same device as is specified by LazyKernelMatrix"))
    end
    if (get_backend(y) != K.Plan.backend)
        throw(ArgumentError("output vector is not on the same device as is specified by LazyKernelMatrix"))
    end
    apply!(K.Plan, K.Ker, K.X, K.Y, y, v)
    return y
end


# create a Jacobi preconditioner object from a standard LazyKernel object
function GetJacobiPrecond(K::LazyKernelMatrix)
    # create a Jacobi execution plan with the same backend and work size
    jplan = JacobiExecutionPlan(K.Plan.backend, K.Plan.workgroup_n)
    J = JacobiPrecond(K.Ker, K.X, K.Y, jplan)
    return J
end

export LazyKernelMatrix
export apply!
export KernelOperator, DirectExecutionPlan, BlockedExecutionPlan
export JacobiPrecond, JacobiExecutionPlan, GetJacobiPrecond
end
