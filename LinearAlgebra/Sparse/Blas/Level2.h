#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Backend/Sparse/Blas/Level2.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level2.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <type_traits>

namespace la::sparse
{
	// y = alpha * op(A) * x + beta * y
	template<MatrixOperation OpA = MatrixOperation::NoOp, IsVector OutVecT, SparseMatrixExpression SparseMatT, IsVector InVecT>
	inline void Dot(OutVecT&& y, const SparseMatT& A, const InVecT& x, const typename std::remove_cvref_t<OutVecT>::ScalarType alpha = 1,
					const typename std::remove_cvref_t<OutVecT>::ScalarType beta = 0) noexcept
	{
		using YType = std::remove_cvref_t<OutVecT>;
		using AType = std::remove_cvref_t<SparseMatT>;
		static_assert(YType::IsMutable);
		static_assert(YType::ProviderValue == AType::ProviderValue);
		assert(y.IsContiguous() && x.IsContiguous());

		if constexpr (IsHostObject<YType> && AType::Format == SparseFormat::CSR)
		{
#if defined(LA_FORCE_KERNEL_SPARSE_L2)
			host::kernel::CsrSpMv(y.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), A.Cols(), x.Data(), OpA, alpha, beta);
#elif defined(LA_FORCE_BACKEND_SPARSE_L2)
			host::cblas::CsrSpMv<OpA>(y, A, x, alpha, beta);
#else
			if constexpr (host::detail::overrideLevel2 && AType::ProviderValue != Provider::Mkl)
				host::kernel::CsrSpMv(y.Data(), A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), A.Cols(), x.Data(), OpA, alpha, beta);
			else
				host::cblas::CsrSpMv<OpA>(y, A, x, alpha, beta);
#endif
		}
		else
		{
			A.Dot(y, x, OpA, alpha, beta);
		}
	}
}	 // namespace la::sparse
