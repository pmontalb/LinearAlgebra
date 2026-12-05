#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Sentinel.h"

#include <cmath>
#include <cstddef>
#include <limits>

namespace la::host::kernel
{
	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr bool Solve1x1(RealT* const __restrict x, const RealT* const __restrict A, const RealT* const __restrict b) noexcept
	{
		const auto det = A[0];
		if (std::abs(det) <= std::numeric_limits<RealT>::epsilon())
		{
			x[0] = la::Sentinel<RealT>();
			return false;
		}
		x[0] = b[0] / det;
		return true;
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr bool Solve2x2(RealT* const __restrict x, const RealT* const __restrict A, const RealT* const __restrict b,
														   const std::size_t rowStrideA, const std::size_t colStrideA, const std::size_t strideX = 1,
														   const std::size_t strideB = 1) noexcept
	{
		const auto a = [&](const std::size_t r, const std::size_t c) noexcept { return A[r * rowStrideA + c * colStrideA]; };
		const auto det = a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0);
		if (std::abs(det) <= std::numeric_limits<RealT>::epsilon())
		{
			x[0] = la::Sentinel<RealT>();
			x[strideX] = la::Sentinel<RealT>();
			return false;
		}
		const auto invDet = RealT { 1 } / det;
		const auto b0 = b[0];
		const auto b1 = b[strideB];
		x[0] = (a(1, 1) * b0 - a(0, 1) * b1) * invDet;
		x[strideX] = (-a(1, 0) * b0 + a(0, 0) * b1) * invDet;
		return true;
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr bool Solve3x3(RealT* const __restrict x, const RealT* const __restrict A, const RealT* const __restrict b,
														   const std::size_t rowStrideA, const std::size_t colStrideA, const std::size_t strideX = 1,
														   const std::size_t strideB = 1) noexcept
	{
		const auto a = [&](const std::size_t r, const std::size_t c) noexcept { return A[r * rowStrideA + c * colStrideA]; };
		const auto c00 = a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1);
		const auto c01 = a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2);
		const auto c02 = a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0);
		const auto det = a(0, 0) * c00 + a(0, 1) * c01 + a(0, 2) * c02;
		if (std::abs(det) <= std::numeric_limits<RealT>::epsilon())
		{
			x[0] = la::Sentinel<RealT>();
			x[strideX] = la::Sentinel<RealT>();
			x[2 * strideX] = la::Sentinel<RealT>();
			return false;
		}
		const auto invDet = RealT { 1 } / det;
		const auto c10 = a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2);
		const auto c11 = a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0);
		const auto c12 = a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1);
		const auto c20 = a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1);
		const auto c21 = a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2);
		const auto c22 = a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0);
		const auto b0 = b[0];
		const auto b1 = b[strideB];
		const auto b2 = b[2 * strideB];
		x[0] = (c00 * b0 + c10 * b1 + c20 * b2) * invDet;
		x[strideX] = (c01 * b0 + c11 * b1 + c21 * b2) * invDet;
		x[2 * strideX] = (c02 * b0 + c12 * b1 + c22 * b2) * invDet;
		return true;
	}
}	 // namespace la::host::kernel
