#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Device/Backend/Dense/Blas/Level2.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdlib>

namespace la::routines::device
{
#define LA_INVOKE_DEVICE_L2(FUNCTION, ...)                                                                                                                                                             \
	if constexpr (DomainT == MemoryDomain::Device)                                                                                                                                                       \
	{                                                                                                                                                                                                  \
		if (!la::routines::cuda::FUNCTION(__VA_ARGS__))                                                                                                                                                \
			std::abort();                                                                                                                                                                              \
	}                                                                                                                                                                                                  \
	else                                                                                                                                                                                               \
		StaticAssertFail<DomainT>()

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Dot(RealT* const __restrict y, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols, const std::size_t ldA,
							  const RealT* const __restrict x, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(y != nullptr);
		LA_ASSUME(A != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_INVOKE_DEVICE_L2(Dot, y, A, nRows, nCols, ldA, x, opA, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedDot(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const std::size_t strideB,
									 const RealT* const __restrict C, const std::size_t strideC, const std::size_t nRowsB, const std::size_t nColsB, const std::size_t nCubes,
									 const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRowsB > 0);
		LA_ASSUME(nColsB > 0);
		LA_ASSUME(nCubes > 0);
		LA_INVOKE_DEVICE_L2(BatchedDot, A, ldA, B, ldB, strideB, C, strideC, nRowsB, nColsB, nCubes, opB, alpha, beta);
	}

#undef LA_INVOKE_DEVICE_L2
}	 // namespace la::routines::device
