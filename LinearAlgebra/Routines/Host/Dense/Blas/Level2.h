#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Host/Kernels/Dense/Blas/Level2.h"
#include "Utilities/Assert.h"
#include "Utilities/Config.h"

#ifdef LA_USE_OPENBLAS
	#include <cblas.h>
#endif

#include <cstddef>
#include <type_traits>

namespace la::routines::host
{
	// y = alpha * op(A) * x + beta * y
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Dot(RealT* const __restrict y, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols, const std::size_t ldA,
							  const RealT* const __restrict x, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(y != nullptr);
		LA_ASSUME(A != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);

#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		if constexpr (std::is_same_v<RealT, float> || std::is_same_v<RealT, double>)
		{
			const auto trans = opA == MatrixOperation::None ? CblasNoTrans : CblasTrans;
			if constexpr (std::is_same_v<RealT, double>)
				cblas_dgemv(CblasColMajor, trans, static_cast<int>(nRows), static_cast<int>(nCols), alpha, A, static_cast<int>(ldA), x, 1, beta, y, 1);
			else
				cblas_sgemv(CblasColMajor, trans, static_cast<int>(nRows), static_cast<int>(nCols), alpha, A, static_cast<int>(ldA), x, 1, beta, y, 1);
			return;
		}
#endif
		if (opA == MatrixOperation::None)
			la::host::kernel::detail::GemvAxpy(y, 1, A, x, 1, alpha, beta, nRows, nCols, ldA);
		else
			la::host::kernel::detail::GemvDot(y, 1, A, x, 1, alpha, beta, nCols, nRows, ldA);
	}

	// A[:, k] = alpha * op(B[k]) * C[:, k] + beta * A[:, k]
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedDot(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const std::size_t strideB,
									 const RealT* const __restrict C, const std::size_t strideC, const std::size_t nRowsB, const std::size_t nColsB, const std::size_t nCubes,
									 const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRowsB > 0);
		LA_ASSUME(nColsB > 0);
		LA_ASSUME(nCubes > 0);

		for (std::size_t k = 0; k < nCubes; ++k)
		{
			RealT* const __restrict yPtr = A + k * ldA;
			const RealT* const __restrict bPtr = B + k * strideB;
			const RealT* const __restrict xPtr = C + k * strideC;

			if (opB == MatrixOperation::None)
				la::host::kernel::detail::GemvAxpy(yPtr, 1, bPtr, xPtr, 1, alpha, beta, nRowsB, nColsB, ldB);
			else
				la::host::kernel::detail::GemvDot(yPtr, 1, bPtr, xPtr, 1, alpha, beta, nColsB, nRowsB, ldB);
		}
	}
}	 // namespace la::routines::host
