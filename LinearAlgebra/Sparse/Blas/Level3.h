#pragma once

#include "Routines/Host/Backend/Sparse/Blas/Level3.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level3.h"

#include "Routines/Device/Backend/Sparse/Blas/Level3.h"

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <type_traits>

namespace la::sparse
{
	// C = alpha * op(A) * B + beta * C  (sparse A * dense B -> dense C)
	template<MatrixOperation OpA = MatrixOperation::NoOp>
	inline void Multiply(IsMatrix auto&& C, const SparseMatrixExpression auto& A, const IsMatrix auto& B, const typename std::remove_cvref_t<decltype(C)>::ScalarType alpha = 1,
						 const typename std::remove_cvref_t<decltype(C)>::ScalarType beta = 0) noexcept
	{
		using CType = std::remove_cvref_t<decltype(C)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(B)>;
		static_assert(CType::ProviderValue == AType::ProviderValue);
		static_assert(CType::ProviderValue == BType::ProviderValue);

		if constexpr (AType::Format == SparseFormat::CSR && IsColumnWiseMatrix<CType> && IsColumnWiseMatrix<BType>)
		{
			if constexpr (IsHostObject<CType>)
			{
#if defined(LA_FORCE_KERNEL_SPARSE_L3)
				host::kernel::CsrSpMm(C.Data(), C.LeadingDimension(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), A.Cols(), B.Data(),
									  B.LeadingDimension(), B.Cols(), OpA, alpha, beta);
#else
				host::cblas::CsrSpMm<OpA>(C, A, B, alpha, beta);
#endif
			}
			else
				device::cblas::CsrSpMm<OpA>(C, A, B, alpha, beta);
		}
		else
			A.Multiply(C, B, OpA, alpha, beta);
	}

	// Sparse x Sparse -> CSR (SpGEMM)
	[[nodiscard]] inline auto Multiply(const SparseMatrixExpression auto& A, const SparseMatrixExpression auto& B) noexcept
	{
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(B)>;
		static_assert(AType::ProviderValue == BType::ProviderValue);
		return A.Multiply(B);
	}
}	 // namespace la::sparse
