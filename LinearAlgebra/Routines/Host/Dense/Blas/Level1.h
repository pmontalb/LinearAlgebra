#pragma once

#include "Enums/MemoryDomain.h"
#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Utilities/Assert.h"

#include <cmath>
#include <cstddef>

namespace la::routines::host
{
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void AddEqual(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const std::size_t strideZ, const std::size_t strideX,
								   const RealT alpha) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		if (strideZ == 1 && strideX == 1)
			la::host::kernel::ScaledMultiplyAddEqual(z, x, alpha, count);
		else
			la::host::kernel::ScaledMultiplyAddEqual(z, x, alpha, count, strideZ, strideX);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Scale(RealT* const __restrict z, const std::size_t count, const std::size_t strideZ, const RealT alpha) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(count > 0);
		if (strideZ == 1)
			la::host::kernel::Scale(z, alpha, count);
		else
			la::host::kernel::Scale(z, alpha, count, strideZ);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE int ArgAbsMin(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		if (strideX == 1)
			return la::host::kernel::AbsoluteMinimumIndex(x, count);

		std::size_t bestIdx = 0;
		RealT bestVal = std::abs(x[0]);
		for (std::size_t i = 1; i < count; ++i)
		{
			const RealT v = std::abs(x[i * strideX]);
			if (v < bestVal)
			{
				bestVal = v;
				bestIdx = i;
			}
		}
		return static_cast<int>(bestIdx);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE int ArgAbsMax(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		if (strideX == 1)
			return la::host::kernel::AbsoluteMaximumIndex(x, count);

		std::size_t bestIdx = 0;
		RealT bestVal = std::abs(x[0]);
		for (std::size_t i = 1; i < count; ++i)
		{
			const RealT v = std::abs(x[i * strideX]);
			if (v > bestVal)
			{
				bestVal = v;
				bestIdx = i;
			}
		}
		return static_cast<int>(bestIdx);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Dot(const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count, const std::size_t strideX = 1,
											 const std::size_t strideY = 1) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(count > 0);
		if (strideX == 1 && strideY == 1)
			return la::host::kernel::Dot(x, y, count);
		return la::host::kernel::Dot(x, strideX, y, strideY, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsoluteSum(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		if (strideX == 1)
			return la::host::kernel::AbsoluteSum(x, count);
		return la::host::kernel::AbsoluteSum(x, count, strideX);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT EuclideanNorm(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		if (strideX == 1)
			return la::host::kernel::EuclideanNorm(x, count);
		return la::host::kernel::EuclideanNorm(x, count, strideX);
	}
}	 // namespace la::routines::host
