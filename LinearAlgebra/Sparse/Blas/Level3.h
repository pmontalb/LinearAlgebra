#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Backend/Sparse/Blas/Level3.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level3.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <type_traits>

namespace la::sparse
{
	// C = alpha * op(A) * B + beta * C  (sparse A * dense B -> dense C)
	template<MatrixOperation OpA = MatrixOperation::NoOp, IsMatrix OutMatT, SparseMatrixExpression SparseMatT, IsMatrix InMatT>
	inline void Multiply(OutMatT&& C, const SparseMatT& A, const InMatT& B, const typename std::remove_cvref_t<OutMatT>::ScalarType alpha = 1,
						 const typename std::remove_cvref_t<OutMatT>::ScalarType beta = 0) noexcept
	{
		using CType = std::remove_cvref_t<OutMatT>;
		using AType = std::remove_cvref_t<SparseMatT>;
		static_assert(CType::IsMutable);
		static_assert(CType::ProviderValue == AType::ProviderValue);

		if constexpr (IsHostObject<CType> && AType::Format == SparseFormat::CSR && IsColumnWiseMatrix<CType> && IsColumnWiseMatrix<std::remove_cvref_t<InMatT>>)
		{
#if defined(LA_FORCE_KERNEL_SPARSE_L3)
			host::kernel::CsrSpMm(C.Data(), C.LeadingDimension(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), A.Cols(), B.Data(),
								  B.LeadingDimension(), B.Cols(), OpA, alpha, beta);
#else
			host::cblas::CsrSpMm<OpA>(C, A, B, alpha, beta);
#endif
		}
		else
		{
			A.Multiply(C, B, OpA, alpha, beta);
		}
	}

	// Sparse x Sparse -> CSR (SpGEMM)
	template<SparseMatrixExpression LhsMatT, SparseMatrixExpression RhsMatT>
		requires (OnHost<std::remove_cvref_t<LhsMatT>::ProviderValue>())
	[[nodiscard]] inline auto Multiply(const LhsMatT& A, const RhsMatT& B) noexcept
	{
		return A.Multiply(B);
	}
}	 // namespace la::sparse
