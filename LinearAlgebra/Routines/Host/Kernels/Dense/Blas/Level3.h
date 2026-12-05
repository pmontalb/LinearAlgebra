#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"

#include <cstddef>

namespace la::host::kernel
{
	template<MatrixOperation OpA = MatrixOperation::NoOp, MatrixOperation OpB = MatrixOperation::NoOp, typename RealT>
	LA_ALWAYS_INLINE constexpr void Multiply(RealT* const __restrict C, const RealT* const __restrict A, const RealT* const __restrict B, const std::size_t m,
											 const std::size_t n, const std::size_t k, const std::size_t rowStrideC, const std::size_t colStrideC,
											 const std::size_t rowStrideA, const std::size_t colStrideA, const std::size_t rowStrideB, const std::size_t colStrideB,
											 const RealT alpha = 1, const RealT beta = 0) noexcept
	{
		if (m == 0 || n == 0)
			return;

		const auto betaIsZero = la::IsEqual(beta, RealT { 0 });
		for (auto i = std::size_t { 0 }; i < m; ++i)
		{
			for (auto j = std::size_t { 0 }; j < n; ++j)
			{
				auto sum = RealT { 0 };
				for (auto p = std::size_t { 0 }; p < k; ++p)
				{
					const auto aVal = (OpA == MatrixOperation::NoOp) ? A[i * rowStrideA + p * colStrideA] : A[p * rowStrideA + i * colStrideA];
					const auto bVal = (OpB == MatrixOperation::NoOp) ? B[p * rowStrideB + j * colStrideB] : B[j * rowStrideB + p * colStrideB];
					sum += aVal * bVal;
				}
				auto& cRef = C[i * rowStrideC + j * colStrideC];
				cRef = betaIsZero ? alpha * sum : beta * cRef + alpha * sum;
			}
		}
	}
}	 // namespace la::host::kernel
