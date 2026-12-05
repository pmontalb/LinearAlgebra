
#pragma once

#include "Enums/Provider.h"
#include "Routines/Device/Cuda/CubWrappers.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdlib>

namespace la::routines::device
{
	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Sum(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		RealT sum {};
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Sum(sum, data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();
		return sum;
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Min(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		RealT min {};
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Min(min, data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();
		return min;
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Max(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		RealT max {};
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Max(max, data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();
		return max;
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsMin(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		RealT absMin {};
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::AbsMin(absMin, data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();
		return absMin;
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsMax(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		RealT absMax {};
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::AbsMax(absMax, data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();
		return absMax;
	}
}	 // namespace la::routines::device
