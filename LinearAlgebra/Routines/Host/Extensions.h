
#pragma once

#include "Enums/MemoryDomain.h"
#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"
#include "Utilities/Assert.h"

#include <cstddef>

namespace la::routines::host
{
	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Sum(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		return la::host::kernel::Sum(data, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Min(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		return la::host::kernel::Minimum(data, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Max(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		return la::host::kernel::Maximum(data, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT AbsMin(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		return la::host::kernel::AbsoluteMinimum(data, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT AbsMax(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		return la::host::kernel::AbsoluteMaximum(data, count);
	}
}	 // namespace la::routines::host
