#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Device/Backend/Dense/Blas/Level3.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdlib>

namespace la::routines::device
{
#define LA_INVOKE_DEVICE_L3(FUNCTION, ...)                                                                                                                                                             \
	if constexpr (DomainT == MemoryDomain::Device)                                                                                                                                                       \
	{                                                                                                                                                                                                  \
		if (!la::routines::cuda::FUNCTION(__VA_ARGS__))                                                                                                                                                \
			std::abort();                                                                                                                                                                              \
	}                                                                                                                                                                                                  \
	else                                                                                                                                                                                               \
		StaticAssertFail<DomainT>()

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void SubMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const RealT* const __restrict C,
									  const std::size_t ldC, const std::size_t m, const std::size_t kDim, const std::size_t n, const MatrixOperation opB, const MatrixOperation opC,
									  const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(m > 0);
		LA_ASSUME(n > 0);
		LA_ASSUME(kDim > 0);
		LA_INVOKE_DEVICE_L3(SubMultiply, A, ldA, B, ldB, C, ldC, m, kDim, n, opB, opC, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedMultiply(RealT* const __restrict A, const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict B, const std::size_t ldB,
										  const std::size_t strideB, const RealT* const __restrict C, const std::size_t ldC, const std::size_t strideC, const std::size_t m,
										  const std::size_t n, const std::size_t kDim, const std::size_t nCubes, const MatrixOperation opB, const MatrixOperation opC,
										  const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(m > 0);
		LA_ASSUME(n > 0);
		LA_ASSUME(kDim > 0);
		LA_ASSUME(nCubes > 0);
		LA_INVOKE_DEVICE_L3(BatchedMultiply, A, ldA, strideA, B, ldB, strideB, C, ldC, strideC, m, n, kDim, nCubes, opB, opC, alpha, beta);
	}

#undef LA_INVOKE_DEVICE_L3
}	 // namespace la::routines::device
