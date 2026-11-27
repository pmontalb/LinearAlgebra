#pragma once

#include "Routines/Host/Backend/Dense/Blas/Level2.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"
#include "../Enums/DiagonalType.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Dense/Enums/TriangularMatrixType.h"
#include "Routines/Host/Kernels/Dense/Blas/Level2.h"

#include <type_traits>

namespace la
{
	template<MatrixOperation OpM = MatrixOperation::NoOp>
	inline void Dot(IsVector auto&& y, const IsMatrix auto& A, const IsVector auto& x, const typename std::remove_cvref_t<decltype(y)>::ScalarType alpha = 1,
					const typename std::remove_cvref_t<decltype(y)>::ScalarType beta = 0) noexcept
	{
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(YType::IsMutable);
		if constexpr (IsHostObject<YType>)
		{
#if defined(LA_FORCE_KERNEL_L2)
			host::kernel::Dot<OpM>(y, A, x, alpha, beta);
#elif defined(LA_FORCE_BACKEND_L2)
			host::cblas::Dot<OpM>(y, A, x, alpha, beta);
#else
			if constexpr (host::detail::overrideLevel2)
				host::kernel::Dot<OpM>(y, A, x, alpha, beta);
			else
				host::cblas::Dot<OpM>(y, A, x, alpha, beta);
#endif
		}
		else
		{
			device::cblas::Dot<OpM>(y, A, x, alpha, beta);
		}
	}

	template<TriangularMatrixType T, DiagonalType D, MatrixOperation OpM = MatrixOperation::NoOp>
	inline void TriangularSolve(IsVector auto&& b, const IsMatrix auto& A) noexcept
	{
		using BType = std::remove_cvref_t<decltype(b)>;
		static_assert(BType::IsMutable);
		static_assert(IsHostObject<BType>, "TriangularSolve is currently supported on host matrices");
		host::cblas::TriangularSolve<T, D, OpM>(b, A);
	}

	template<MatrixOperation OpA = MatrixOperation::NoOp>
	inline void BatchedDot(IsMatrix auto&& Y, const IsTensor auto& A, const IsMatrix auto& X, const typename std::remove_cvref_t<decltype(Y)>::ScalarType alpha = 1,
						   const typename std::remove_cvref_t<decltype(Y)>::ScalarType beta = 0) noexcept
	{
		using YType = std::remove_cvref_t<decltype(Y)>;
		static_assert(YType::IsMutable);
		if constexpr (IsHostObject<YType>)
		{
			for (std::size_t k = 0; k < A.Slices(); ++k)
				Dot<OpA>(Y.Column(k), A.Slice(k), X.Column(k), alpha, beta);
		}
		else
		{
			A.BatchedDot(Y, X, OpA, alpha, beta);
		}
	}
}	 // namespace la
