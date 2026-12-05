
#pragma once

#include "Enums/MemoryDomain.h"
#include "Routines/Device/Cuda/CubWrappers.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdlib>

namespace la::routines::device
{
	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Sum(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		RealT sum {};
		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::Sum(sum, data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();
		return sum;
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Min(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		RealT min {};
		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::Min(min, data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();
		return min;
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Max(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		RealT max {};
		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::Max(max, data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();
		return max;
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsMin(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		RealT absMin {};
		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::AbsMin(absMin, data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();
		return absMin;
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsMax(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		RealT absMax {};
		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::AbsMax(absMax, data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();
		return absMax;
	}
}	 // namespace la::routines::device
