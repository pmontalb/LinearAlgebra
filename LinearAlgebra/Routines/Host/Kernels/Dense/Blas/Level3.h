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

	template<typename RealT>
	LA_ALWAYS_INLINE void BatchedMultiply(RealT* const __restrict A, const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict B, const std::size_t ldB,
										  const std::size_t strideB, const RealT* const __restrict C, const std::size_t ldC, const std::size_t strideC, const std::size_t m,
										  const std::size_t n, const std::size_t kDim, const std::size_t nCubes, const MatrixOperation opB, const MatrixOperation opC,
										  const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(m > 0);
		LA_ASSUME(n > 0);
		LA_ASSUME(kDim > 0);
		LA_ASSUME(nCubes > 0);

		const bool betaIsZero = la::IsEqual(beta, RealT { 0 });
		for (std::size_t b = 0; b < nCubes; ++b)
		{
			RealT* const __restrict aPtr = A + b * strideA;
			const RealT* const __restrict bPtr = B + b * strideB;
			const RealT* const __restrict cPtr = C + b * strideC;
			for (std::size_t j = 0; j < n; ++j)
			{
				for (std::size_t i = 0; i < m; ++i)
				{
					RealT sum { 0 };
					for (std::size_t p = 0; p < kDim; ++p)
					{
						const RealT bVal = (opB == MatrixOperation::None) ? bPtr[i + p * ldB] : bPtr[p + i * ldB];
						const RealT cVal = (opC == MatrixOperation::None) ? cPtr[p + j * ldC] : cPtr[j + p * ldC];
						sum += bVal * cVal;
					}
					aPtr[i + j * ldA] = betaIsZero ? alpha * sum : beta * aPtr[i + j * ldA] + alpha * sum;
				}
			}
		}
	}
}	 // namespace la::host::kernel
