#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Compare.h"

#include <cassert>
#include <cstddef>
#include <type_traits>

namespace la::host::kernel
{
	template<MatrixOperation OpA = MatrixOperation::NoOp, MatrixOperation OpB = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE constexpr void Multiply(IsMatrix auto&& C, const IsMatrix auto& A, const IsMatrix auto& B, const typename std::decay_t<decltype(C)>::ScalarType alpha = 1,
								   const typename std::decay_t<decltype(C)>::ScalarType beta = 0) noexcept
	{
		static_assert(IsHostObject<decltype(C)> && IsHostObject<decltype(A)> && IsHostObject<decltype(B)>);
		const std::size_t m = (OpA == MatrixOperation::NoOp) ? A.Rows() : A.Cols();
		const std::size_t kA = (OpA == MatrixOperation::NoOp) ? A.Cols() : A.Rows();
		const std::size_t n = (OpB == MatrixOperation::NoOp) ? B.Cols() : B.Rows();
		assert(kA == ((OpB == MatrixOperation::NoOp) ? B.Rows() : B.Cols()));
		assert(C.Rows() == m && C.Cols() == n);

		if (m == 0 || n == 0)
			return;

		using RealT = typename std::decay_t<decltype(C)>::ScalarType;
		const bool betaIsZero = la::IsEqual(beta, RealT { 0 });
		for (std::size_t i = 0; i < m; ++i)
		{
			for (std::size_t j = 0; j < n; ++j)
			{
				RealT sum { 0 };
				for (std::size_t p = 0; p < kA; ++p)
				{
					const auto aVal = (OpA == MatrixOperation::NoOp) ? A(i, p) : A(p, i);
					const auto bVal = (OpB == MatrixOperation::NoOp) ? B(p, j) : B(j, p);
					sum += aVal * bVal;
				}
				C(i, j) = betaIsZero ? alpha * sum : beta * C(i, j) + alpha * sum;
			}
		}
	}
}	 // namespace la::host::kernel
