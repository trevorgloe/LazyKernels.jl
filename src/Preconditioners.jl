# preconditioners for LazyKernelMatrix objects
# Preconditioners are subtypes of AbstractLazyKernel objects but their execution plan is different than a regular one
# They contain the same data otherwise

struct JacobiPrecond{T,Ke} <: AbstractLazyKernel{T}
    Ker::Ke
    X::AbstractArray{T}
    Y::AbstractArray{T}
    Plan::JacobiExecutionPlan
end
