#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level3.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <type_traits>

namespace la::host::cblas
{
	// C = alpha * op(A) * B + beta * C  (sparse CSR A * column-major dense B -> column-major dense C)
	template<MatrixOperation OpA = MatrixOperation::NoOp, IsMatrix OutMatT, SparseMatrixExpression SparseMatT, IsMatrix InMatT>
	LA_ALWAYS_INLINE void CsrSpMm(OutMatT&& C, const SparseMatT& A, const InMatT& B, const typename std::remove_cvref_t<OutMatT>::ScalarType alpha = 1,
						const typename std::remove_cvref_t<OutMatT>::ScalarType beta = 0) noexcept
	{
		using CType = std::remove_cvref_t<OutMatT>;
		using AType = std::remove_cvref_t<SparseMatT>;
		static_assert(CType::IsMutable);
		static_assert(IsHostObject<CType> && IsHostObject<AType>);
		static_assert(AType::Format == SparseFormat::CSR);
		static_assert(IsColumnWiseMatrix<CType> && IsColumnWiseMatrix<std::remove_cvref_t<InMatT>>);

		if (A.NonZeroes() == 0)
		{
			kernel::CsrSpMm(C.Data(), C.LeadingDimension(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), A.Cols(), B.Data(),
							B.LeadingDimension(), B.Cols(), OpA, alpha, beta);
			return;
		}

#if defined(LA_USE_MKL)
		using RealT = typename CType::ScalarType;
		if constexpr (std::is_same_v<RealT, double> || std::is_same_v<RealT, float>)
		{
			sparse_matrix_t mklA = reinterpret_cast<sparse_matrix_t>(A.ThirdPartyHandle());
			const bool ownsHandle = (mklA == nullptr);
			if (ownsHandle)
			{
				auto* const rowPtr = const_cast<int*>(A.OuterPointers().Data());
				auto* const colIdx = const_cast<int*>(A.InnerIndices().Data());
				auto* const vals = const_cast<RealT*>(A.Values().Data());
				if constexpr (std::is_same_v<RealT, double>)
					mkl_sparse_d_create_csr(&mklA, SPARSE_INDEX_BASE_ZERO, static_cast<int>(A.Rows()), static_cast<int>(A.Cols()), rowPtr, rowPtr + 1, colIdx, vals);
				else
					mkl_sparse_s_create_csr(&mklA, SPARSE_INDEX_BASE_ZERO, static_cast<int>(A.Rows()), static_cast<int>(A.Cols()), rowPtr, rowPtr + 1, colIdx, vals);
			}
			const sparse_operation_t op = (OpA == MatrixOperation::Transpose) ? SPARSE_OPERATION_TRANSPOSE : SPARSE_OPERATION_NON_TRANSPOSE;
			const matrix_descr descr { SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_FULL, SPARSE_DIAG_NON_UNIT };
			if constexpr (std::is_same_v<RealT, double>)
				mkl_sparse_d_mm(op, alpha, mklA, descr, SPARSE_LAYOUT_COLUMN_MAJOR, B.Data(), static_cast<int>(B.Cols()), static_cast<int>(B.LeadingDimension()), beta, C.Data(),
								static_cast<int>(C.LeadingDimension()));
			else
				mkl_sparse_s_mm(op, alpha, mklA, descr, SPARSE_LAYOUT_COLUMN_MAJOR, B.Data(), static_cast<int>(B.Cols()), static_cast<int>(B.LeadingDimension()), beta, C.Data(),
								static_cast<int>(C.LeadingDimension()));
			if (ownsHandle)
				mkl_sparse_destroy(mklA);
			return;
		}
#endif
		kernel::CsrSpMm(C.Data(), C.LeadingDimension(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), A.Cols(), B.Data(),
						B.LeadingDimension(), B.Cols(), OpA, alpha, beta);
	}
}	 // namespace la::host::cblas
