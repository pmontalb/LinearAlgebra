#pragma once

#include "../../Utilities/Concepts.h"
#include "../../Utilities/Config.h"
#include "Routines/Host/Kernels/Sparse/Lapack/IterativeSolvers.h"
#include "Sparse/Matrix/SparseMatrix.h"

#ifdef LA_USE_MKL
	#include "../Solvers/PardisoLuSparseSolver.h"
#endif

#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace la::sparse
{
	namespace cg
	{
		template<IsVector PrecondVecT, SparseMatrixExpression SparseMatT>
		[[nodiscard]] inline bool Factor(PrecondVecT&& invDiag, const SparseMatT& A) noexcept
		{
			using PType = std::remove_cvref_t<PrecondVecT>;
			using AType = std::remove_cvref_t<SparseMatT>;
			static_assert(PType::IsMutable);
			static_assert(IsHostObject<PType> && AType::Format == SparseFormat::CSR);
			assert(A.Rows() == A.Cols());
			assert(invDiag.Size() == A.Rows());
			assert(invDiag.IsContiguous());

			return host::kernel::JacobiFactor(invDiag.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows());
		}

		template<IsVector OutVecT, SparseMatrixExpression SparseMatT, IsVector InVecT, IsVector PrecondVecT>
		[[nodiscard]] inline auto Solve(OutVecT&& x, const SparseMatT& A, const InVecT& b, const PrecondVecT& invDiag, const std::size_t maxIterations = 0,
										const typename std::remove_cvref_t<OutVecT>::ScalarType tolerance =
											std::sqrt(std::numeric_limits<typename std::remove_cvref_t<OutVecT>::ScalarType>::epsilon())) noexcept
		{
			using XType = std::remove_cvref_t<OutVecT>;
			using AType = std::remove_cvref_t<SparseMatT>;
			static_assert(XType::IsMutable);
			static_assert(IsHostObject<XType> && AType::Format == SparseFormat::CSR);
			assert(A.Rows() == A.Cols());
			assert(x.Size() == A.Cols() && b.Size() == A.Rows() && invDiag.Size() == A.Rows());
			assert(x.IsContiguous() && b.IsContiguous() && invDiag.IsContiguous());

			return host::kernel::ConjugateGradient(x.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), b.Data(), invDiag.Data(),
												   maxIterations, tolerance);
		}

		template<IsVector OutVecT, SparseMatrixExpression SparseMatT, IsVector InVecT>
		[[nodiscard]] inline auto Solve(OutVecT&& x, const SparseMatT& A, const InVecT& b, const std::size_t maxIterations = 0,
										const typename std::remove_cvref_t<OutVecT>::ScalarType tolerance =
											std::sqrt(std::numeric_limits<typename std::remove_cvref_t<OutVecT>::ScalarType>::epsilon())) noexcept
		{
			using XType = std::remove_cvref_t<OutVecT>;
			using AType = std::remove_cvref_t<SparseMatT>;
			static_assert(XType::IsMutable);
			static_assert(IsHostObject<XType> && AType::Format == SparseFormat::CSR);
			assert(A.Rows() == A.Cols());
			assert(x.Size() == A.Cols() && b.Size() == A.Rows());
			assert(x.IsContiguous() && b.IsContiguous());

			return host::kernel::ConjugateGradient(x.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), b.Data(), maxIterations, tolerance);
		}
	}	 // namespace cg

	namespace bicgstab
	{
		template<IsVector PrecondVecT, SparseMatrixExpression SparseMatT>
		[[nodiscard]] inline bool Factor(PrecondVecT&& invDiag, const SparseMatT& A) noexcept
		{
			using PType = std::remove_cvref_t<PrecondVecT>;
			using AType = std::remove_cvref_t<SparseMatT>;
			static_assert(PType::IsMutable);
			static_assert(IsHostObject<PType> && AType::Format == SparseFormat::CSR);
			assert(A.Rows() == A.Cols());
			assert(invDiag.Size() == A.Rows());
			assert(invDiag.IsContiguous());

			return host::kernel::JacobiFactor(invDiag.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows());
		}

		template<IsVector OutVecT, SparseMatrixExpression SparseMatT, IsVector InVecT, IsVector PrecondVecT>
		[[nodiscard]] inline auto Solve(OutVecT&& x, const SparseMatT& A, const InVecT& b, const PrecondVecT& invDiag, const std::size_t maxIterations = 0,
										const typename std::remove_cvref_t<OutVecT>::ScalarType tolerance =
											std::sqrt(std::numeric_limits<typename std::remove_cvref_t<OutVecT>::ScalarType>::epsilon())) noexcept
		{
			using XType = std::remove_cvref_t<OutVecT>;
			using AType = std::remove_cvref_t<SparseMatT>;
			static_assert(XType::IsMutable);
			static_assert(IsHostObject<XType> && AType::Format == SparseFormat::CSR);
			assert(A.Rows() == A.Cols());
			assert(x.Size() == A.Cols() && b.Size() == A.Rows() && invDiag.Size() == A.Rows());
			assert(x.IsContiguous() && b.IsContiguous() && invDiag.IsContiguous());

			return host::kernel::BiCgStab(x.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), b.Data(), invDiag.Data(), maxIterations,
										  tolerance);
		}

		template<IsVector OutVecT, SparseMatrixExpression SparseMatT, IsVector InVecT>
		[[nodiscard]] inline auto Solve(OutVecT&& x, const SparseMatT& A, const InVecT& b, const std::size_t maxIterations = 0,
										const typename std::remove_cvref_t<OutVecT>::ScalarType tolerance =
											std::sqrt(std::numeric_limits<typename std::remove_cvref_t<OutVecT>::ScalarType>::epsilon())) noexcept
		{
			using XType = std::remove_cvref_t<OutVecT>;
			using AType = std::remove_cvref_t<SparseMatT>;
			static_assert(XType::IsMutable);
			static_assert(IsHostObject<XType> && AType::Format == SparseFormat::CSR);
			assert(A.Rows() == A.Cols());
			assert(x.Size() == A.Cols() && b.Size() == A.Rows());
			assert(x.IsContiguous() && b.IsContiguous());

			return host::kernel::BiCgStab(x.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), b.Data(), maxIterations, tolerance);
		}
	}	 // namespace bicgstab

	// Unified sparse linear solve A * x = b obeying LA_FORCE_KERNEL_SPARSE_SOLVERS / LA_FORCE_BACKEND_SPARSE_SOLVERS
	template<IsVector OutVecT, SparseMatrixExpression SparseMatT, IsVector InVecT>
	[[nodiscard]] inline bool Solve(OutVecT&& x, const SparseMatT& A, const InVecT& b) noexcept
	{
		using XType = std::remove_cvref_t<OutVecT>;
		using AType = std::remove_cvref_t<SparseMatT>;
		static_assert(XType::IsMutable);
		static_assert(IsHostObject<XType> && AType::Format == SparseFormat::CSR);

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
}	 // namespace la::sparse
