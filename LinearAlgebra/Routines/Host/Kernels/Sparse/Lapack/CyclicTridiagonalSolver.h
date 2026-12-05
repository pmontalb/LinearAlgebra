#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include <Simd.h>

#include <concepts>
#include <cstddef>

namespace la::host::kernel
{
	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr bool CyclicShermanMorrisonSetup(RealT* const __restrict diag, RealT* const __restrict u, RealT* const __restrict scalars,
															   const std::size_t nRows, const RealT bottomLeft, const RealT topRight) noexcept
	{
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(u != nullptr);
		LA_ASSUME(scalars != nullptr);
		LA_ASSUME(nRows >= 2);
		const RealT d0 = diag[0];
		const RealT gamma = la::IsNotEqual(d0, RealT { 0 }) ? -d0 : RealT { 1 };
		const RealT betaOverGamma = topRight / gamma;
		diag[0] = d0 - gamma;
		diag[nRows - 1] -= bottomLeft * betaOverGamma;
		u[0] = gamma;
		u[nRows - 1] = bottomLeft;
		scalars[0] = betaOverGamma;
		return true;
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr bool CyclicShermanMorrisonFinalize(RealT* const __restrict scalars, const RealT* const __restrict z, const std::size_t nRows) noexcept
	{
		LA_ASSUME(scalars != nullptr);
		LA_ASSUME(z != nullptr);
		LA_ASSUME(nRows >= 2);
		const RealT denom = RealT { 1 } + z[0] + scalars[0] * z[nRows - 1];
		LA_ASSUME(la::IsNotEqual(denom, RealT { 0 }));
		scalars[1] = RealT { 1 } / denom;
		return true;
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr bool CyclicShermanMorrisonUpdate(RealT* const __restrict X, const RealT* const __restrict z, const RealT* const __restrict scalars,
																const std::size_t nRows, const std::size_t nCols, const std::size_t ldX) noexcept
	{
		LA_ASSUME(X != nullptr);
		LA_ASSUME(z != nullptr);
		LA_ASSUME(scalars != nullptr);
		LA_ASSUME(nRows >= 2);
		LA_ASSUME(nCols >= 1);
		const RealT betaOverGamma = scalars[0];
		const RealT invDenom = scalars[1];
		constexpr std::size_t lanes = simd::LaneCount<RealT>();

		for (std::size_t col = 0; col < nCols; ++col)
		{
			RealT* const __restrict colPtr = X + col * ldX;
			const RealT factor = (colPtr[0] + betaOverGamma * colPtr[nRows - 1]) * invDenom;
			const auto factorVec = simd::Pack<RealT>::Broadcast(factor);

			std::size_t i = 0;
			for (; i + lanes <= nRows; i += lanes)
			{
				const auto xVec = simd::LoadUnaligned<RealT>(colPtr + i);
				const auto zVec = simd::LoadUnaligned<RealT>(z + i);
				simd::StoreUnaligned(colPtr + i, simd::Fnma(factorVec, zVec, xVec));
			}
			for (; i < nRows; ++i)
				colPtr[i] -= factor * z[i];
		}
		return true;
	}
}	 // namespace la::host::kernel
