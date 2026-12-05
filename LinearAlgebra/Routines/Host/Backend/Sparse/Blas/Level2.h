#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level2.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <cassert>
#include <type_traits>

namespace la::host::cblas
{
	// y = alpha * op(A) * x + beta * y
	template<MatrixOperation OpA = MatrixOperation::NoOp, IsVector OutVecT, SparseMatrixExpression SparseMatT, IsVector InVecT>
	LA_ALWAYS_INLINE void CsrSpMv(OutVecT&& y, const SparseMatT& A, const InVecT& x, const typename std::remove_cvref_t<OutVecT>::ScalarType alpha = 1,
						const typename std::remove_cvref_t<OutVecT>::ScalarType beta = 0) noexcept
	{
		using YType = std::remove_cvref_t<OutVecT>;
		using AType = std::remove_cvref_t<SparseMatT>;
		static_assert(YType::IsMutable);
		static_assert(IsHostObject<YType> && IsHostObject<AType>);
		static_assert(AType::Format == SparseFormat::CSR);
		LA_ASSUME(y.IsContiguous());
		LA_ASSUME(x.IsContiguous());

		if (A.NonZeroes() == 0)
		{
			kernel::CsrSpMv(y.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), A.Cols(), x.Data(), OpA, alpha, beta);
			return;
		}

#if defined(LA_USE_MKL)
		using RealT = typename YType::ScalarType;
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
				mkl_sparse_d_mv(op, alpha, mklA, descr, x.Data(), beta, y.Data());
			else
				mkl_sparse_s_mv(op, alpha, mklA, descr, x.Data(), beta, y.Data());
			if (ownsHandle)
				mkl_sparse_destroy(mklA);
			return;
		}
#endif
		kernel::CsrSpMv(y.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), A.Cols(), x.Data(), OpA, alpha, beta);
	}
}	 // namespace la::host::cblas
