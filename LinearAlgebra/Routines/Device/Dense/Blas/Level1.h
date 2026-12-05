#pragma once

#include "Enums/Provider.h"
#include "Routines/Device/Backend/Dense/Blas/Level1.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdlib>

namespace la::routines::device
{
#define LA_INVOKE_DEVICE_L1(FUNCTION, ...)                                                                                                                                                             \
	if constexpr (ProviderT == Provider::cuBlas)                                                                                                                                                       \
	{                                                                                                                                                                                                  \
		if (!la::routines::cuda::FUNCTION(__VA_ARGS__))                                                                                                                                                \
			std::abort();                                                                                                                                                                              \
	}                                                                                                                                                                                                  \
	else                                                                                                                                                                                               \
		StaticAssertFail<ProviderT>()

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void AddEqual(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const std::size_t strideZ, const std::size_t strideX,
								   const RealT alpha) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		LA_INVOKE_DEVICE_L1(AddEqual, z, x, count, strideZ, strideX, alpha);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void Scale(RealT* const __restrict z, const std::size_t count, const std::size_t strideZ, const RealT alpha) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(count > 0);
		LA_INVOKE_DEVICE_L1(Scale, z, count, strideZ, alpha);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE int ArgAbsMin(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		int argMin = -1;
		LA_INVOKE_DEVICE_L1(ArgAbsMin, argMin, x, count, strideX);
		return argMin;
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE int ArgAbsMax(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		int argMax = -1;
		LA_INVOKE_DEVICE_L1(ArgAbsMax, argMax, x, count, strideX);
		return argMax;
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Dot(const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count, const std::size_t strideX = 1,
											 const std::size_t strideY = 1) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(count > 0);
		RealT result {};
		LA_INVOKE_DEVICE_L1(Dot, result, x, y, count, strideX, strideY);
		return result;
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsoluteSum(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		RealT result {};
		LA_INVOKE_DEVICE_L1(AbsoluteSum, result, x, count, strideX);
		return result;
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT EuclideanNorm(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		RealT norm {};
		LA_INVOKE_DEVICE_L1(EuclideanNorm, norm, x, count, strideX);
		return norm;
	}

#undef LA_INVOKE_DEVICE_L1
}	 // namespace la::routines::device
