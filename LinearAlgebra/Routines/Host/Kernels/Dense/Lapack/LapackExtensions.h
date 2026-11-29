#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Sentinel.h"

#include <cassert>
#include <cmath>
#include <limits>
#include <type_traits>

namespace la::host::kernel
{
	template<IsVector OutVecT, IsMatrix MatrixT, IsVector RhsVecT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr bool Solve1x1(OutVecT& x, const MatrixT& A, const RhsVecT& b) noexcept
	{
		using RealT = typename std::remove_cvref_t<MatrixT>::ScalarType;
		assert(x.Size() == 1 && b.Size() == 1);
		const RealT det = A(0, 0);
		if (std::abs(det) <= std::numeric_limits<RealT>::epsilon())
		{
			x[0] = la::Sentinel<RealT>();
			return false;
		}
		x[0] = b[0] / det;
		return true;
	}

	template<IsVector OutVecT, IsMatrix MatrixT, IsVector RhsVecT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr bool Solve2x2(OutVecT& x, const MatrixT& A, const RhsVecT& b) noexcept
	{
		using RealT = typename std::remove_cvref_t<MatrixT>::ScalarType;
		assert(x.Size() == 2 && b.Size() == 2);
		const RealT det = A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0);
		if (std::abs(det) <= std::numeric_limits<RealT>::epsilon())
		{
			x[0] = la::Sentinel<RealT>();
			x[1] = la::Sentinel<RealT>();
			return false;
		}
		const RealT invDet = RealT { 1 } / det;
		x[0] = (A(1, 1) * b[0] - A(0, 1) * b[1]) * invDet;
		x[1] = (-A(1, 0) * b[0] + A(0, 0) * b[1]) * invDet;
		return true;
	}

	template<IsVector OutVecT, IsMatrix MatrixT, IsVector RhsVecT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr bool Solve3x3(OutVecT& x, const MatrixT& A, const RhsVecT& b) noexcept
	{
		using RealT = typename std::remove_cvref_t<MatrixT>::ScalarType;
		assert(x.Size() == 3 && b.Size() == 3);
		const RealT c00 = A(1, 1) * A(2, 2) - A(1, 2) * A(2, 1);
		const RealT c01 = A(1, 2) * A(2, 0) - A(1, 0) * A(2, 2);
		const RealT c02 = A(1, 0) * A(2, 1) - A(1, 1) * A(2, 0);
		const RealT det = A(0, 0) * c00 + A(0, 1) * c01 + A(0, 2) * c02;
		if (std::abs(det) <= std::numeric_limits<RealT>::epsilon())
		{
			x[0] = la::Sentinel<RealT>();
			x[1] = la::Sentinel<RealT>();
			x[2] = la::Sentinel<RealT>();
			return false;
		}
		const RealT invDet = RealT { 1 } / det;
		const RealT c10 = A(0, 2) * A(2, 1) - A(0, 1) * A(2, 2);
		const RealT c11 = A(0, 0) * A(2, 2) - A(0, 2) * A(2, 0);
		const RealT c12 = A(0, 1) * A(2, 0) - A(0, 0) * A(2, 1);
		const RealT c20 = A(0, 1) * A(1, 2) - A(0, 2) * A(1, 1);
		const RealT c21 = A(0, 2) * A(1, 0) - A(0, 0) * A(1, 2);
		const RealT c22 = A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0);
		x[0] = (c00 * b[0] + c10 * b[1] + c20 * b[2]) * invDet;
		x[1] = (c01 * b[0] + c11 * b[1] + c21 * b[2]) * invDet;
		x[2] = (c02 * b[0] + c12 * b[1] + c22 * b[2]) * invDet;
		return true;
	}
}	 // namespace la::host::kernel
