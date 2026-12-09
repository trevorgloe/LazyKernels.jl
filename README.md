# LazyKernels.jl

[![Build Status](https://github.com/trevorgloe/LazyKernels.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/trevorgloe/LazyKernels.jl/actions/workflows/CI.yml?query=branch%3Amain)

A julia package to easily implement lazily evaluated, non-allocating kernel matrices on the GPU/CPU through a platform-agnostic interface.

## TO DO
- [x] Overload regular linear algebra `mul!` and test with Krylov.jl
- [x] Add symmetric variant so only one set of points is stored
- [ ] Test with KernelFunctions.jl to see if we can get compatability
- [x] Add batched matrix multiply and move low level kernels to ExecutionPlan.jl
- [x] Add tests
- [ ] Add Lazy views so we can do indexing like $K[1:4,1:4]$
- [ ] Add display operator so it stops erroring in the terminal

## TO DO (further down the road)
- [ ] Sparse approximation methods
    - [ ] Hierarchical matrices (possibly integrate with Hmatrices.jl
    - [ ] Nystrom approximation (possibly integrate with RPCholseky.jl or AcceleratedRPCholseky.jl)
- [ ] Log determinant calculation
- [ ] $tr(A^{-1}B)$ calculation
- [ ] Preconditioning methods for Krylov algorithms
- [ ] Sparse threshold approximation
