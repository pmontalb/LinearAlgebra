#pragma once

#include "Routines/Host/Backend/Sparse/Blas/Level2.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level2.h"

#include "Routines/Device/Backend/Sparse/Blas/Level2.h"

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <type_traits>

namespace la::sparse
{
	// y = alpha * op(A) * x + beta * y
	template<MatrixOperation OpA = MatrixOperation::NoOp>
	inline void Dot(IsVector auto&& y, const SparseMatrixExpression auto& A, const IsVector auto& x, const typename std::remove_cvref_t<decltype(y)>::ScalarType alpha = 1,
					const typename std::remove_cvref_t<decltype(y)>::ScalarType beta = 0) noexcept
	{
		using YType = std::remove_cvref_t<decltype(y)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(YType::ProviderValue == AType::ProviderValue);
		static_assert(YType::ProviderValue == XType::ProviderValue);

		if constexpr (AType::Format == SparseFormat::CSR)
		{
			if constexpr (IsHostObject<YType>)
			{
				LA_ASSUME(y.IsContiguous());
				LA_ASSUME(x.IsContiguous());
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
				device::cblas::CsrSpMv<OpA>(y, A, x, alpha, beta);
		}
		else
			A.Dot(y, x, OpA, alpha, beta);
	}
}	 // namespace la::sparse
