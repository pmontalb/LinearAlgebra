#pragma once

#include "Routines/Host/Backend/Dense/Blas/Level2.h"
#include "Routines/Host/Kernels/Dense/Blas/Level2.h"

#include "Routines/Device/Backend/Dense/Blas/Level2.h"

#include "Dense/Enums/DiagonalType.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Dense/Enums/TriangularMatrixType.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <cstddef>
#include <type_traits>

namespace la
{
	template<MatrixOperation OpM = MatrixOperation::NoOp>
	inline void Dot(IsVector auto&& y, const IsMatrix auto& A, const IsVector auto& x, const typename std::remove_cvref_t<decltype(y)>::ScalarType alpha = 1,
					const typename std::remove_cvref_t<decltype(y)>::ScalarType beta = 0) noexcept
	{
		using YType = std::remove_cvref_t<decltype(y)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(YType::ProviderValue == AType::ProviderValue);
		static_assert(YType::ProviderValue == XType::ProviderValue);

		if constexpr (IsHostObject<YType>)
		{
#if defined(LA_FORCE_KERNEL_L2)
			const auto nRows = A.Rows();
			const auto nCols = A.Cols();
			if constexpr (OpM == MatrixOperation::NoOp)
			{
				LA_ASSUME(y.Size() == nRows);
				LA_ASSUME(x.Size() == nCols);
			}
			else
			{
				LA_ASSUME(y.Size() == nCols);
				LA_ASSUME(x.Size() == nRows);
			}
			host::kernel::Dot<AType::Layout, OpM>(y.Data(), A.Data(), x.Data(), nRows, nCols, A.RowStride(), A.ColStride(), alpha, beta, y.Stride(), x.Stride());
#elif defined(LA_FORCE_BACKEND_L2)
			host::cblas::Dot<OpM>(y, A, x, alpha, beta);
#else
			if constexpr (host::detail::overrideLevel2)
			{
				const auto nRows = A.Rows();
				const auto nCols = A.Cols();
				if constexpr (OpM == MatrixOperation::NoOp)
				{
					LA_ASSUME(y.Size() == nRows);
					LA_ASSUME(x.Size() == nCols);
				}
				else
				{
					LA_ASSUME(y.Size() == nCols);
					LA_ASSUME(x.Size() == nRows);
				}
				host::kernel::Dot<AType::Layout, OpM>(y.Data(), A.Data(), x.Data(), nRows, nCols, A.RowStride(), A.ColStride(), alpha, beta, y.Stride(), x.Stride());
			}
			else
				host::cblas::Dot<OpM>(y, A, x, alpha, beta);
#endif
		}
		else
			device::cblas::Dot<OpM>(y, A, x, alpha, beta);
	}

	template<TriangularMatrixType T, DiagonalType D, MatrixOperation OpM = MatrixOperation::NoOp>
	inline void TriangularSolve(IsVector auto&& b, const IsMatrix auto& A) noexcept
	{
		using BType = std::remove_cvref_t<decltype(b)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		static_assert(BType::ProviderValue == AType::ProviderValue);

		if constexpr (IsHostObject<BType>)
			host::cblas::TriangularSolve<T, D, OpM>(b, A);
		else
			device::cblas::TriangularSolve<T, D, OpM>(b, A);
	}

	template<MatrixOperation OpA = MatrixOperation::NoOp>
	inline void BatchedDot(IsMatrix auto&& Y, const IsTensor auto& A, const IsMatrix auto& X, const typename std::remove_cvref_t<decltype(Y)>::ScalarType alpha = 1,
						   const typename std::remove_cvref_t<decltype(Y)>::ScalarType beta = 0) noexcept
	{
		using YType = std::remove_cvref_t<decltype(Y)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using XType = std::remove_cvref_t<decltype(X)>;
		static_assert(YType::ProviderValue == AType::ProviderValue);
		static_assert(YType::ProviderValue == XType::ProviderValue);

		if constexpr (IsHostObject<YType>)
		{
			for (std::size_t k = 0; k < A.Slices(); ++k)
				Dot<OpA>(Y.Column(k), A.Slice(k), X.Column(k), alpha, beta);
		}
		else
			device::cblas::BatchedDot<OpA>(Y, A, X, alpha, beta);
	}
}	 // namespace la
