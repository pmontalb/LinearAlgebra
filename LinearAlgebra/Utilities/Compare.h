#pragma once

#include "IgnoreWarning.h"

#include <algorithm>
#include <concepts>
#include <limits>

namespace la
{
	namespace detail
	{
		template<std::floating_point RealT>
		[[nodiscard]] constexpr RealT Abs(const RealT value) noexcept
		{
			return (value < RealT { 0 }) ? -value : value;
		}
	}	 // namespace detail

	template<std::floating_point RealT>
	inline constexpr RealT defaultTolerance = std::numeric_limits<RealT>::epsilon() * RealT { 16 };

	// Direct == / != comparison (handles both floating-point with -Wfloat-equal suppressed and integral types)
	template<typename T>
	[[nodiscard]] constexpr bool IsEqual(const T a, const T b) noexcept
	{
		if constexpr (std::floating_point<T>)
		{
__START_IGNORING_WARNINGS__
#if defined(__clang__) || defined(__GNUC__)
__IGNORE_WARNING__("-Wfloat-equal")
#endif
			return a == b;
__STOP_IGNORING_WARNINGS__
		}
		else
		{
			return a == b;
		}
	}

	template<typename T>
	[[nodiscard]] constexpr bool IsNotEqual(const T a, const T b) noexcept
	{
		return !IsEqual(a, b);
	}

	// Absolute-tolerance equality / inequality
	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool eqa(const RealT a, const RealT b, const RealT absTol = defaultTolerance<RealT>) noexcept
	{
		return detail::Abs(a - b) <= absTol;
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool neqa(const RealT a, const RealT b, const RealT absTol = defaultTolerance<RealT>) noexcept
	{
		return !eqa(a, b, absTol);
	}

	// Relative-tolerance equality / inequality
	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool eqr(const RealT a, const RealT b, const RealT relTol = defaultTolerance<RealT>) noexcept
	{
		const RealT scale = (std::max)(detail::Abs(a), detail::Abs(b));
		return detail::Abs(a - b) <= relTol * scale;
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool neqr(const RealT a, const RealT b, const RealT relTol = defaultTolerance<RealT>) noexcept
	{
		return !eqr(a, b, relTol);
	}

	// Combined (automatic abs/rel switch) equality / inequality
	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool eqx(const RealT a, const RealT b, const RealT absTol = defaultTolerance<RealT>, const RealT relTol = defaultTolerance<RealT>) noexcept
	{
		const RealT scale = (std::max)(detail::Abs(a), detail::Abs(b));
		return detail::Abs(a - b) <= (std::max)(absTol, relTol * scale);
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool neqx(const RealT a, const RealT b, const RealT absTol = defaultTolerance<RealT>, const RealT relTol = defaultTolerance<RealT>) noexcept
	{
		return !eqx(a, b, absTol, relTol);
	}

	// Default tolerant equality / inequality (delegates to eqa with default tolerance)
	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool eq(const RealT a, const RealT b) noexcept
	{
		return eqa(a, b);
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool neq(const RealT a, const RealT b) noexcept
	{
		return !eq(a, b);
	}

	// Ordering comparisons
	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool gt(const RealT a, const RealT b) noexcept
	{
		return a > b;
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool lt(const RealT a, const RealT b) noexcept
	{
		return a < b;
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool geq(const RealT a, const RealT b) noexcept
	{
		return a > b || eq(a, b);
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool geqa(const RealT a, const RealT b, const RealT absTol = defaultTolerance<RealT>) noexcept
	{
		return a > b || eqa(a, b, absTol);
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool geqr(const RealT a, const RealT b, const RealT relTol = defaultTolerance<RealT>) noexcept
	{
		return a > b || eqr(a, b, relTol);
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool geqx(const RealT a, const RealT b, const RealT absTol = defaultTolerance<RealT>, const RealT relTol = defaultTolerance<RealT>) noexcept
	{
		return a > b || eqx(a, b, absTol, relTol);
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool leq(const RealT a, const RealT b) noexcept
	{
		return a < b || eq(a, b);
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool leqa(const RealT a, const RealT b, const RealT absTol = defaultTolerance<RealT>) noexcept
	{
		return a < b || eqa(a, b, absTol);
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool leqr(const RealT a, const RealT b, const RealT relTol = defaultTolerance<RealT>) noexcept
	{
		return a < b || eqr(a, b, relTol);
	}

	template<std::floating_point RealT>
	[[nodiscard]] constexpr bool leqx(const RealT a, const RealT b, const RealT absTol = defaultTolerance<RealT>, const RealT relTol = defaultTolerance<RealT>) noexcept
	{
		return a < b || eqx(a, b, absTol, relTol);
	}
}	 // namespace la
