#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include "Utilities/CompileTimeFor.h"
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

		std::size_t i = 1;
		if (!std::is_constant_evaluated() && simd::LaneCount<RealT>() > 1)
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			constexpr std::size_t step = 4 * lanes;
			if (M > step + 1)
			{
				const std::size_t vecEnd = 1 + ((M - 2) & ~(step - 1));
				for (; i < vecEnd; i += step)
				{
					la::For<4>(
						[&](const auto u) LA_NOEXCEPT_ALWAYS_INLINE
						{
							constexpr std::size_t off = decltype(u)::value * lanes;
							const auto l = simd::LoadUnaligned<RealT>(lower + i + off);
							const auto d = simd::LoadUnaligned<RealT>(diag + i + off);
							const auto up = simd::LoadUnaligned<RealT>(upper + i + off);
							auto r = l * simd::LoadUnaligned<RealT>(x + i - 1 + off);
							r = simd::Fma(d, simd::LoadUnaligned<RealT>(x + i + off), r);
							r = simd::Fma(up, simd::LoadUnaligned<RealT>(x + i + 1 + off), r);
							simd::StoreUnaligned(y + i + off, r);
						});
				}
			}
			for (; i + lanes <= M - 1; i += lanes)
			{
				const auto l = simd::LoadUnaligned<RealT>(lower + i);
				const auto d = simd::LoadUnaligned<RealT>(diag + i);
				const auto u = simd::LoadUnaligned<RealT>(upper + i);
				auto r = l * simd::LoadUnaligned<RealT>(x + i - 1);
				r = simd::Fma(d, simd::LoadUnaligned<RealT>(x + i), r);
				r = simd::Fma(u, simd::LoadUnaligned<RealT>(x + i + 1), r);
				simd::StoreUnaligned(y + i, r);
			}
		}

		for (; i < M - 1; ++i)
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

	template<typename RealT>
	LA_ALWAYS_INLINE void TridiagonalDot(RealT* const __restrict y, const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
										 const RealT* const __restrict x, const std::size_t n, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(y != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(n >= 3);

		if constexpr (std::floating_point<RealT>)
		{
			if (opA == MatrixOperation::None && la::IsEqual(alpha, RealT { 1 }) && la::IsEqual(beta, RealT { 0 }))
			{
				Dot(y, lower, diag, upper, x, n);
				return;
			}
		}

		const auto* const __restrict lowerDiag = opA == MatrixOperation::None ? lower : (upper - 1);
		const auto* const __restrict upperDiag = opA == MatrixOperation::None ? upper : (lower + 1);

		y[0] = alpha * (diag[0] * x[0] + upperDiag[0] * x[1]) + beta * y[0];
		for (std::size_t i = 1; i < n - 1; ++i)
			y[i] = alpha * (lowerDiag[i] * x[i - 1] + diag[i] * x[i] + upperDiag[i] * x[i + 1]) + beta * y[i];
		y[n - 1] = alpha * (lowerDiag[n - 1] * x[n - 2] + diag[n - 1] * x[n - 1]) + beta * y[n - 1];
	}
}	 // namespace la::host::kernel
