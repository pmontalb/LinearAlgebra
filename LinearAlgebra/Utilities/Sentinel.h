#pragma once

#include "Utilities/Compare.h"

#include <cmath>
#include <concepts>
#include <limits>

namespace la
{
	template<std::floating_point RealT>
	[[nodiscard]] constexpr RealT Sentinel() noexcept
	{
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ != 0)
		return std::numeric_limits<RealT>::max();
#else
		return std::numeric_limits<RealT>::quiet_NaN();
#endif
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool IsValid(const RealT value) noexcept
	{
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ != 0)
		return la::IsNotEqual(value, Sentinel<RealT>());
#else
		// LCOV_EXCL_START
		if (std::is_constant_evaluated())
			return la::IsEqual(value, value);
		// LCOV_EXCL_STOP
		return std::isfinite(value);
#endif
	}
}	 // namespace la::
