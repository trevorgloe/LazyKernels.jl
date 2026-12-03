# preconditioners for LazyKernelMatrix objects
# Preconditioners are subtypes of LazyKernelMatrix objects but their execution plan is different than a regular one
# They contain the same data otherwise

# abstract type Preconditioner end # abstract preconditioner type
#
# struct JacobiPrecond{T,Ke,P<:AbstractExecutionPlan} <: Preconditioner
#     Ker::Ke
#     X::AbstractArray{T}
#     Y::AbstractArray{T}
#     Plan::P
# end
struct JacobiPrecond{T,Ke,P<:AbstractExecutionPlan} <: LazyKernelMatrix
    Ker::Ke
    X::AbstractArray{T}
    Y::AbstractArray{T}
    Plan::P
end

# function to applt J^-1 (J inverse) to v, and store the answer in y
# NOTE: Although it has the same name as the mat-vec multiply function, it does a linear solve for the diagonal J
function apply!()
    # just distribute each diagonal element over threads
    @kernel function invker!(y, Ker, X, Y, v)
        i = @index(Global)
        Di = Ker(X, Y, i, i)
        y[i] = v[i] / Di # invert the diagonal element-wise
    end

    kernel! = invker!(J.Plan.backend, J.Plan.workgroup_n)
    kernel!(y, J.Ker, J.X, J.Y, v; ndrange=length(y))
    syncrhonize(J.Plan.backend)
end
