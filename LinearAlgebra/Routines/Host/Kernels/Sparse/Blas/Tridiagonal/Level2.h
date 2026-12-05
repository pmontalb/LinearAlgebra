#pragma once

#include "Utilities/Assert.h"
#include <Simd.h>

#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace la::host::kernel
{
	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void Dot(RealT* const __restrict y, const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
					   const RealT* const __restrict x, const std::size_t M) noexcept
	{
		LA_ASSUME(M >= 3);

		y[0] = diag[0] * x[0] + upper[0] * x[1];

		for (std::size_t i = 1; i < M - 1; ++i)
		{
			y[i] = lower[i] * x[i - 1];
			y[i] += diag[i] * x[i];
			y[i] += upper[i] * x[i + 1];
		}

		y[M - 1] = lower[M - 1] * x[M - 2] + diag[M - 1] * x[M - 1];
	}

	namespace detail
	{
		template<std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void DotEqualScalar(RealT* const __restrict y, const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
									  const std::size_t M) noexcept
		{
			auto xim1 = y[0];
			auto xi = y[1];

			y[0] = diag[0] * xim1 + upper[0] * xi;

			for (std::size_t i = 1; i < M - 1; ++i)
			{
				const auto xip1 = y[i + 1];
				y[i] = lower[i] * xim1;
				y[i] += diag[i] * xi;
				y[i] += upper[i] * xip1;

				xim1 = xi;
				xi = xip1;
			}

			y[M - 1] = lower[M - 1] * xim1 + diag[M - 1] * xi;
		}

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void DotEqualVectorized(RealT* const __restrict y, const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
									   const std::size_t M) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			const auto x0 = y[0];
			const auto y0New = diag[0] * x0 + upper[0] * y[1];

			std::size_t i = 1;
			auto xim1 = x0;

			if (1 + lanes <= M - 1)
			{
				auto rPrev = simd::LoadUnaligned<RealT>(lower + i) * simd::LoadUnaligned<RealT>(y + i - 1);
				rPrev = simd::Fma(simd::LoadUnaligned<RealT>(diag + i), simd::LoadUnaligned<RealT>(y + i), rPrev);
				rPrev = simd::Fma(simd::LoadUnaligned<RealT>(upper + i), simd::LoadUnaligned<RealT>(y + i + 1), rPrev);
				y[0] = y0New;

				for (i = 1 + lanes; i + lanes <= M - 1; i += lanes)
				{
					auto r = simd::LoadUnaligned<RealT>(lower + i) * simd::LoadUnaligned<RealT>(y + i - 1);
					r = simd::Fma(simd::LoadUnaligned<RealT>(diag + i), simd::LoadUnaligned<RealT>(y + i), r);
					r = simd::Fma(simd::LoadUnaligned<RealT>(upper + i), simd::LoadUnaligned<RealT>(y + i + 1), r);
					simd::StoreUnaligned(y + i - lanes, rPrev);
					rPrev = r;
				}

				xim1 = y[i - 1];
				simd::StoreUnaligned(y + i - lanes, rPrev);
			}
			else
				y[0] = y0New;

			if (i < M - 1)
			{
				const auto rem = (M - 1) - i;
				LA_ASSUME(rem < lanes);
				for (std::size_t j = 0; j < rem; ++j)
				{
					const auto idx = i + j;
					const auto xi = y[idx];
					y[idx] = lower[idx] * xim1 + diag[idx] * xi + upper[idx] * y[idx + 1];
					xim1 = xi;
				}
			}
			y[M - 1] = lower[M - 1] * xim1 + diag[M - 1] * y[M - 1];
		}
	}	 // namespace detail

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void DotEqual(RealT* const __restrict y, const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
							const std::size_t M) noexcept
	{
		LA_ASSUME(M >= 3);

		// LCOV_EXCL_START
		if (std::is_constant_evaluated() || simd::LaneCount<RealT>() == 1)
		{
			detail::DotEqualScalar(y, lower, diag, upper, M);
			return;
		}
		// LCOV_EXCL_STOP

		detail::DotEqualVectorized(y, lower, diag, upper, M);
	}
}	 // namespace la::host::kernel
