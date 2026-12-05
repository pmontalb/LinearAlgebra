#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include "Utilities/Config.h"

#ifdef LA_USE_OPENBLAS
	#include <cblas.h>
#endif

#include <cstddef>
#include <type_traits>

namespace la::routines::host
{
	// A = alpha * op(B) * op(C) + beta * A
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void SubMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const RealT* const __restrict C,
									  const std::size_t ldC, const std::size_t m, const std::size_t kDim, const std::size_t n, const MatrixOperation opB, const MatrixOperation opC,
									  const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(m > 0);
		LA_ASSUME(n > 0);
		LA_ASSUME(kDim > 0);

#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		if constexpr (std::is_same_v<RealT, float> || std::is_same_v<RealT, double>)
		{
			const auto transB = opB == MatrixOperation::None ? CblasNoTrans : CblasTrans;
			const auto transC = opC == MatrixOperation::None ? CblasNoTrans : CblasTrans;
			if constexpr (std::is_same_v<RealT, double>)
				cblas_dgemm(CblasColMajor, transB, transC, static_cast<int>(m), static_cast<int>(n), static_cast<int>(kDim), alpha, B, static_cast<int>(ldB), C,
							static_cast<int>(ldC), beta, A, static_cast<int>(ldA));
			else
				cblas_sgemm(CblasColMajor, transB, transC, static_cast<int>(m), static_cast<int>(n), static_cast<int>(kDim), alpha, B, static_cast<int>(ldB), C,
							static_cast<int>(ldC), beta, A, static_cast<int>(ldA));
			return;
		}
#endif
		const bool betaIsZero = la::IsEqual(beta, RealT { 0 });
		for (std::size_t j = 0; j < n; ++j)
		{
			for (std::size_t i = 0; i < m; ++i)
			{
				RealT sum { 0 };
				for (std::size_t p = 0; p < kDim; ++p)
				{
					const RealT bVal = (opB == MatrixOperation::None) ? B[i + p * ldB] : B[p + i * ldB];
					const RealT cVal = (opC == MatrixOperation::None) ? C[p + j * ldC] : C[j + p * ldC];
					sum += bVal * cVal;
				}
				A[i + j * ldA] = betaIsZero ? alpha * sum : beta * A[i + j * ldA] + alpha * sum;
			}
		}
	}

	// A[k] = alpha * op(B[k]) * op(C[k]) + beta * A[k]
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedMultiply(RealT* const __restrict A, const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict B, const std::size_t ldB,
										  const std::size_t strideB, const RealT* const __restrict C, const std::size_t ldC, const std::size_t strideC, const std::size_t m,
										  const std::size_t n, const std::size_t kDim, const std::size_t nCubes, const MatrixOperation opB, const MatrixOperation opC,
										  const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(m > 0);
		LA_ASSUME(n > 0);
		LA_ASSUME(kDim > 0);
		LA_ASSUME(nCubes > 0);

		for (std::size_t b = 0; b < nCubes; ++b)
			SubMultiply<DomainT>(A + b * strideA, ldA, B + b * strideB, ldB, C + b * strideC, ldC, m, kDim, n, opB, opC, alpha, beta);
	}
}	 // namespace la::routines::host
