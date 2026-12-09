using LazyKernels
using Test
using KernelAbstractions
using LinearAlgebra
#
# @testset "RBF kernel tests" begin
#         n = 20
#         X = randn(Float32, n, 2)
#         Y = randn(Float32, n, 2)
#         function RBF(θ, X, Y, I, J)
#                 normsq = zero(eltype(X))
#                 for i in 1:size(X, 2)
#                         normsq += (X[I, i] - Y[J, i])^2
#                 end
#                 return θ[1] * exp(-normsq / θ[2])
#         end
#         θ = (1.0f0, 1.0f0)
#         Ker = KernelOperator(RBF, θ)
#         back = CPU()
#         plan = DirectExecutionPlan(back, 64)
#         K = LazyKernelMatrix(X, Y, Ker, plan)
#         v = randn(Float32, n)
#         y = zeros(Float32, n)
#         testK = zeros(Float32, n, n)
#         for i in 1:n
#                 for j in 1:n
#                         testK[i, j] = RBF(θ, X, Y, i, j)
#                 end
#         end
#         testy = zeros(Float32, n)
#         mul!(y, K, v) # lazy kernel
#         mul!(testy, testK, v) # dense kernel
#         @test maximum(abs.(y - testy)) < 1e-3
#
#         vbad = randn(Float32, n + 1)
#         ybad = zeros(Float32, n + 1)
#         @test_throws ArgumentError mul!(y, K, vbad)
#         @test_throws ArgumentError mul!(ybad, K, v)
# end
#
# @testset "Jacobi preconditioner tests" begin
#         n = 20
#         X = randn(Float32, n, 2)
#         Y = Float32.(X + 1e-3 * randn(Float32, n, 2)) # use a slightly modified Y so that the diagonal elements are not too close to 0
#         function DotProd(θ, X, Y, I, J)
#                 val = 0.0
#                 for i in 1:size(X, 2)
#                         val += X[I, i] * Y[J, i]
#                 end
#                 return θ[1] * val
#         end
#         θ = (1.0f0)
#         Ker = KernelOperator(DotProd, θ)
#         back = CPU()
#         plan = DirectExecutionPlan(back, 64)
#         K = LazyKernelMatrix(X, Y, Ker, plan)
#         J = GetJacobiPrecond(K)
#         # test creation is correct
#         @test size(J, 1) == size(K, 1)
#         @test size(J, 2) == size(K, 2)
#         @test isa(J.Plan, JacobiExecutionPlan)
#         v = randn(Float32, n)
#         y = zeros(Float32, n)
#         testD = zeros(n)
#         for i in 1:n
#                 testD[i] = DotProd(θ, X, Y, i, i)
#         end
#         testy = v .* inv.(testD)
#         y = J * v
#
#         # test correctness
#         @test maximum(abs.(y - testy)) < 1e-3
# end

@testset "Tests with hand-written RBF kernel operator" begin
        n = 20
        X = randn(Float32, n, 2)
        Y = randn(Float32, n, 2)
        function RBF(θ, X, Y, I, J)
                normsq = zero(eltype(X))
                for i in 1:size(X, 2)
                        normsq += (X[I, i] - Y[J, i])^2
                end
                return θ[1] * exp(-normsq / θ[2])
        end
        θ = (1.0f0, 1.0f0)
        Ker = KernelOperator(RBF, θ)
        X = randn(Float32, n, 2)
        Y = randn(Float32, n, 2)
        function RBF(θ, X, Y, I, J)
                normsq = zero(eltype(X))
                for i in 1:size(X, 2)
                        normsq += (X[I, i] - Y[J, i])^2
                end
                return θ[1] * exp(-normsq / θ[2])
        end
        θ = (1.0f0, 1.0f0)
        Ker = KernelOperator(RBF, θ)

        @testset "Asymetric matrix on CPU" begin
                back = CPU()
                plan = DirectExecutionPlan(back, 64)
                K = LazyKernelMatrix(X, Y, Ker, plan)
                v = randn(Float32, n)
                y = zeros(Float32, n)
                testK = zeros(Float32, n, n)
                for i in 1:n
                        for j in 1:n
                                testK[i, j] = RBF(θ, X, Y, i, j)
                        end
                end
                testy = zeros(Float32, n)
                mul!(y, K, v) # lazy kernel
                mul!(testy, testK, v) # dense kernel
                @test maximum(abs.(y - testy)) < 1e-3

                # test dimension mismatch errors
                vbad = randn(Float32, n + 1)
                ybad = zeros(Float32, n + 1)
                @test_throws ArgumentError mul!(y, K, vbad)
                @test_throws ArgumentError mul!(ybad, K, v)

        end

        @testset "Jacobi preconditioner on CPU" begin
                Y = Float32.(X + 1e-3 * randn(Float32, n, 2)) # use a slightly modified Y so that the diagonal elements are not too close to 0
                back = CPU()
                plan = DirectExecutionPlan(back, 64)
                K = LazyKernelMatrix(X, Y, Ker, plan)
                J = GetJacobiPrecond(K)
                # test creation is correct
                @test size(J, 1) == size(K, 1)
                @test size(J, 2) == size(K, 2)
                @test isa(J.Plan, JacobiExecutionPlan)
                v = randn(Float32, n)
                y = zeros(Float32, n)
                testD = zeros(n)
                for i in 1:n
                        testD[i] = RBF(θ, X, Y, i, i)
                end
                testy = v .* inv.(testD)
                y = J * v

                # test correctness
                @test maximum(abs.(y - testy)) < 1e-3

                # test errors
                vbad = randn(Float32, n + 1)
                ybad = zeros(Float32, n + 1)
                @test_throws ArgumentError mul!(y, J, vbad)
                @test_throws ArgumentError mul!(ybad, J, v)
        end

        @testset "Symmetric matrix on CPU" begin
                back = CPU()
                plan = DirectExecutionPlan(back, 64)
                Ks = SymmetricLazyKernelMatrix(X, Ker, plan)
                v = randn(Float32, n)
                y = zeros(Float32, n)
                testK = zeros(Float32, n, n)
                for i in 1:n
                        for j in 1:n
                                testK[i, j] = RBF(θ, X, X, i, j)
                        end
                end
                testy = zeros(Float32, n)

                # test correctness
                mul!(y, Ks, v) # lazy kernel
                mul!(testy, testK, v) # dense kernel
                @test maximum(abs.(y - testy)) < 1e-3

                # test errors
                vbad = randn(Float32, n + 1)
                ybad = zeros(Float32, n + 1)
                @test_throws ArgumentError mul!(y, Ks, vbad)
                @test_throws ArgumentError mul!(ybad, Ks, v)
        end
end
