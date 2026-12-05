#pragma once

#include "Routines/Host/Kernels/Sparse/Lapack/IterativeSolvers.h"

#include "Routines/Device/Backend/Sparse/Lapack/Lapack.h"

#include "Sparse/Matrix/SparseMatrix.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#ifdef LA_USE_MKL
	#include "Sparse/Solvers/PardisoLuSparseSolver.h"
#endif

#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace la::sparse
{
	namespace cg
	{
		[[nodiscard]] inline bool Factor(IsVector auto&& invDiag, const SparseMatrixExpression auto& A) noexcept
		{
			using PType = std::remove_cvref_t<decltype(invDiag)>;
			using AType = std::remove_cvref_t<decltype(A)>;
			static_assert(PType::ProviderValue == AType::ProviderValue);
			static_assert(IsHostObject<PType> && AType::Format == SparseFormat::CSR);
			LA_ASSUME(A.Rows() == A.Cols());
			LA_ASSUME(invDiag.Size() == A.Rows());
			LA_ASSUME(invDiag.IsContiguous());

			return host::kernel::cg::Factor(invDiag.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows());
		}

		[[nodiscard]] inline auto Solve(IsVector auto&& x, const SparseMatrixExpression auto& A, const IsVector auto& b, const IsVector auto& invDiag,
										const std::size_t maxIterations = 0,
										const typename std::remove_cvref_t<decltype(x)>::ScalarType tolerance =
											std::sqrt(std::numeric_limits<typename std::remove_cvref_t<decltype(x)>::ScalarType>::epsilon())) noexcept
		{
			using XType = std::remove_cvref_t<decltype(x)>;
			using AType = std::remove_cvref_t<decltype(A)>;
			using BType = std::remove_cvref_t<decltype(b)>;
			using PType = std::remove_cvref_t<decltype(invDiag)>;
			static_assert(XType::ProviderValue == AType::ProviderValue);
			static_assert(XType::ProviderValue == BType::ProviderValue);
			static_assert(XType::ProviderValue == PType::ProviderValue);
			static_assert(IsHostObject<XType> && AType::Format == SparseFormat::CSR);
			LA_ASSUME(A.Rows() == A.Cols());
			LA_ASSUME(x.Size() == A.Cols());
			LA_ASSUME(b.Size() == A.Rows());
			LA_ASSUME(invDiag.Size() == A.Rows());
			LA_ASSUME(x.IsContiguous());
			LA_ASSUME(b.IsContiguous());
			LA_ASSUME(invDiag.IsContiguous());

			return host::kernel::cg::Solve(x.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), b.Data(), invDiag.Data(), maxIterations,
										   tolerance);
		}

		[[nodiscard]] inline auto Solve(IsVector auto&& x, const SparseMatrixExpression auto& A, const IsVector auto& b, const std::size_t maxIterations = 0,
										const typename std::remove_cvref_t<decltype(x)>::ScalarType tolerance =
											std::sqrt(std::numeric_limits<typename std::remove_cvref_t<decltype(x)>::ScalarType>::epsilon())) noexcept
		{
			using XType = std::remove_cvref_t<decltype(x)>;
			using AType = std::remove_cvref_t<decltype(A)>;
			using BType = std::remove_cvref_t<decltype(b)>;
			static_assert(XType::ProviderValue == AType::ProviderValue);
			static_assert(XType::ProviderValue == BType::ProviderValue);
			static_assert(IsHostObject<XType> && AType::Format == SparseFormat::CSR);
			LA_ASSUME(A.Rows() == A.Cols());
			LA_ASSUME(x.Size() == A.Cols());
			LA_ASSUME(b.Size() == A.Rows());
			LA_ASSUME(x.IsContiguous());
			LA_ASSUME(b.IsContiguous());

			return host::kernel::cg::Solve(x.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), b.Data(), maxIterations, tolerance);
		}
	}	 // namespace cg

	namespace bicgstab
	{
		[[nodiscard]] inline bool Factor(IsVector auto&& invDiag, const SparseMatrixExpression auto& A) noexcept
		{
			using PType = std::remove_cvref_t<decltype(invDiag)>;
			using AType = std::remove_cvref_t<decltype(A)>;
			static_assert(PType::ProviderValue == AType::ProviderValue);
			static_assert(IsHostObject<PType> && AType::Format == SparseFormat::CSR);
			LA_ASSUME(A.Rows() == A.Cols());
			LA_ASSUME(invDiag.Size() == A.Rows());
			LA_ASSUME(invDiag.IsContiguous());

			return host::kernel::bicgstab::Factor(invDiag.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows());
		}

		[[nodiscard]] inline auto Solve(IsVector auto&& x, const SparseMatrixExpression auto& A, const IsVector auto& b, const IsVector auto& invDiag,
										const std::size_t maxIterations = 0,
										const typename std::remove_cvref_t<decltype(x)>::ScalarType tolerance =
											std::sqrt(std::numeric_limits<typename std::remove_cvref_t<decltype(x)>::ScalarType>::epsilon())) noexcept
		{
			using XType = std::remove_cvref_t<decltype(x)>;
			using AType = std::remove_cvref_t<decltype(A)>;
			using BType = std::remove_cvref_t<decltype(b)>;
			using PType = std::remove_cvref_t<decltype(invDiag)>;
			static_assert(XType::ProviderValue == AType::ProviderValue);
			static_assert(XType::ProviderValue == BType::ProviderValue);
			static_assert(XType::ProviderValue == PType::ProviderValue);
			static_assert(IsHostObject<XType> && AType::Format == SparseFormat::CSR);
			LA_ASSUME(A.Rows() == A.Cols());
			LA_ASSUME(x.Size() == A.Cols());
			LA_ASSUME(b.Size() == A.Rows());
			LA_ASSUME(invDiag.Size() == A.Rows());
			LA_ASSUME(x.IsContiguous());
			LA_ASSUME(b.IsContiguous());
			LA_ASSUME(invDiag.IsContiguous());

			return host::kernel::bicgstab::Solve(x.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), b.Data(), invDiag.Data(), maxIterations,
												 tolerance);
		}

		[[nodiscard]] inline auto Solve(IsVector auto&& x, const SparseMatrixExpression auto& A, const IsVector auto& b, const std::size_t maxIterations = 0,
										const typename std::remove_cvref_t<decltype(x)>::ScalarType tolerance =
											std::sqrt(std::numeric_limits<typename std::remove_cvref_t<decltype(x)>::ScalarType>::epsilon())) noexcept
		{
			using XType = std::remove_cvref_t<decltype(x)>;
			using AType = std::remove_cvref_t<decltype(A)>;
			using BType = std::remove_cvref_t<decltype(b)>;
			static_assert(XType::ProviderValue == AType::ProviderValue);
			static_assert(XType::ProviderValue == BType::ProviderValue);
			static_assert(IsHostObject<XType> && AType::Format == SparseFormat::CSR);
			LA_ASSUME(A.Rows() == A.Cols());
			LA_ASSUME(x.Size() == A.Cols());
			LA_ASSUME(b.Size() == A.Rows());
			LA_ASSUME(x.IsContiguous());
			LA_ASSUME(b.IsContiguous());

			return host::kernel::bicgstab::Solve(x.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), b.Data(), maxIterations, tolerance);
		}
	}	 // namespace bicgstab

	// Unified sparse linear solve A * x = b obeying LA_FORCE_KERNEL_SPARSE_SOLVERS / LA_FORCE_BACKEND_SPARSE_SOLVERS
	[[nodiscard]] inline bool Solve(IsVector auto&& x, const SparseMatrixExpression auto& A, const IsVector auto& b) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(b)>;
		static_assert(XType::ProviderValue == AType::ProviderValue);
		static_assert(XType::ProviderValue == BType::ProviderValue);
		static_assert(AType::Format == SparseFormat::CSR);

		if constexpr (IsHostObject<XType>)
		{
#if defined(LA_FORCE_KERNEL_SPARSE_SOLVERS)
			return bicgstab::Solve(x, A, b).converged;
#elif defined(LA_FORCE_BACKEND_SPARSE_SOLVERS)
	#if defined(LA_USE_MKL)
			if constexpr (AType::ProviderValue == Provider::Mkl)
			{
				using RealT = typename XType::ScalarType;
				SparseMatrix<RealT, Provider::Mkl> ownedA(A.View());
				PardisoLuSparseSolver<RealT, Provider::Mkl> solver;
				if (!solver.Precompute(ownedA))
					return false;
				Matrix<RealT, Provider::Mkl> sol(x.Size(), 1);
				if (!solver.Solve(sol, b.AsMatrix()))
					return false;
				x.CopyFrom(sol.Column(0));
				return true;
			}
	#endif
			return bicgstab::Solve(x, A, b).converged;
#else
	#if defined(LA_USE_MKL)
			if constexpr (AType::ProviderValue == Provider::Mkl)
			{
				using RealT = typename XType::ScalarType;
				SparseMatrix<RealT, Provider::Mkl> ownedA(A.View());
				PardisoLuSparseSolver<RealT, Provider::Mkl> solver;
				if (!solver.Precompute(ownedA))
					return false;
				Matrix<RealT, Provider::Mkl> sol(x.Size(), 1);
				if (!solver.Solve(sol, b.AsMatrix()))
					return false;
				x.CopyFrom(sol.Column(0));
				return true;
			}
	#endif
			return bicgstab::Solve(x, A, b).converged;
#endif
		}
		else
			return device::lapacke::sparse::Solve(x, A, b);
	}
}	 // namespace la::sparse
