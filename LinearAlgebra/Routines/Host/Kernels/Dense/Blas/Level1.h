#pragma once

#include "IgnoreWarning.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include "Utilities/CompileTimeFor.h"
#include "Utilities/Sentinel.h"
#include <Simd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <type_traits>

namespace la::host::kernel
{
	// ------------------------------------------------------------------------
	// Dot
	// ------------------------------------------------------------------------

	namespace detail
	{
		template<std::floating_point RealT>
		[[nodiscard]] [[gnu::noinline]] RealT DotProductLarge(const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count) noexcept
		{
			return simd::DotProduct<RealT, 8>(x, y, count);
		}

		template<std::floating_point RealT>
		[[nodiscard]] [[gnu::noinline]] RealT EuclideanNormSquaredLarge(const RealT* const __restrict x, const std::size_t count) noexcept
		{
			return simd::EuclideanNormSquared<RealT, 8>(x, count);
		}
	}	 // namespace detail

	template<typename RealT>
		requires(std::floating_point<RealT> || std::is_arithmetic_v<RealT>)
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Dot(const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				if (count < lanes)
					return simd::detail::SubWidthDot(x, y, count);
#if SIMD_HAS_AVX512F
				if constexpr (lanes >= 8)
				{
					if (count < 4 * lanes)
						return simd::detail::HalfWidthDotProduct<RealT, 1>(x, y, count);
					if (count < 32 * lanes)
						return simd::DotProduct<RealT, 2>(x, y, count);
					if (count > 64 * lanes)
						return detail::DotProductLarge(x, y, count);
					return simd::DotProduct<RealT, 4>(x, y, count);
				}
#endif
				if (count < 4 * lanes)
					return simd::DotProduct<RealT, 1>(x, y, count);
				if (count > 64 * lanes)
					return detail::DotProductLarge(x, y, count);
				return simd::DotProduct<RealT, 4>(x, y, count);
			}
		}
		// LCOV_EXCL_START

		RealT acc = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
			acc += x[i] * y[i];
		return acc;
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
		requires(std::floating_point<RealT> || std::is_arithmetic_v<RealT>)
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Dot(const RealT* const __restrict x, const std::size_t incX, const RealT* const __restrict y, const std::size_t incY,
													   const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 0);
		LA_ASSUME(incY > 0);
		LA_ASSUME(incX > 1 || incY > 1);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
				return simd::DotProduct(x, incX, y, incY, count);
		}
		// LCOV_EXCL_START

		RealT acc = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
			acc += x[i * incX] * y[i * incY];
		return acc;
		// LCOV_EXCL_STOP
	}

	// ------------------------------------------------------------------------
	// EuclideanNormSquared & EuclideanNorm
	// ------------------------------------------------------------------------

	template<std::floating_point RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT EuclideanNormSquared(const RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			if (count < lanes)
				return simd::detail::SubWidthEuclideanNormSquared(x, count);
#if SIMD_HAS_AVX512F
			if constexpr (lanes >= 8)
			{
				if (count < 4 * lanes)
					return simd::detail::HalfWidthEuclideanNormSquared<RealT, 1>(x, count);
				if (count < 32 * lanes)
					return simd::EuclideanNormSquared<RealT, 2>(x, count);
				if (count > 64 * lanes)
					return detail::EuclideanNormSquaredLarge(x, count);
				return simd::EuclideanNormSquared<RealT, 4>(x, count);
			}
#endif
			if (count < 4 * lanes)
				return simd::EuclideanNormSquared<RealT, 1>(x, count);
			if (count > 64 * lanes)
				return detail::EuclideanNormSquaredLarge(x, count);
			return simd::EuclideanNormSquared<RealT, 4>(x, count);
		}
		// LCOV_EXCL_START

		RealT acc = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
			acc += x[i] * x[i];
		return acc;
		// LCOV_EXCL_STOP
	}

	template<std::floating_point RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT EuclideanNormSquared(const RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		if (!std::is_constant_evaluated())
			return simd::EuclideanNormSquared(x, count, incX);

		// LCOV_EXCL_START
		RealT acc = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
		{
			const RealT v = x[i * incX];
			acc += v * v;
		}
		return acc;
		// LCOV_EXCL_STOP
	}

	namespace detail
	{
		template<std::floating_point RealT>
		[[nodiscard]] [[gnu::noinline, gnu::cold]] RealT EuclideanNormScaledFallback(const RealT* const __restrict x, const std::size_t count) noexcept
		{
			RealT maxAbs = RealT { 0 };
			for (std::size_t i = 0; i < count; ++i)
				maxAbs = std::max(maxAbs, std::abs(x[i]));

			if (la::IsEqual(maxAbs, RealT { 0 }))
				return RealT { 0 };

			RealT scaledSum = RealT { 0 };
			for (std::size_t i = 0; i < count; ++i)
			{
				const RealT s = x[i] / maxAbs;
				scaledSum += s * s;
			}
			return maxAbs * std::sqrt(scaledSum);
		}
	}	 // namespace detail

	template<std::floating_point RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT EuclideanNorm(const RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);

		const RealT sq = EuclideanNormSquared(x, count);
		const RealT candidate = std::sqrt(sq);
		if (la::IsValid(candidate)) [[likely]]
			return candidate;

		return detail::EuclideanNormScaledFallback(x, count);
	}

	template<std::floating_point RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT EuclideanNorm(const RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);

		const RealT sq = EuclideanNormSquared(x, count, incX);
		const RealT candidate = std::sqrt(sq);
		if (la::IsValid(candidate))
			return candidate;

		RealT maxAbs = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
			maxAbs = std::max(maxAbs, std::abs(x[i * incX]));

		if (la::IsEqual(maxAbs, RealT { 0 }))
			return RealT { 0 };

		RealT scaledSum = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
		{
			const RealT s = x[i * incX] / maxAbs;
			scaledSum += s * s;
		}
		return maxAbs * std::sqrt(scaledSum);
	}

	// ------------------------------------------------------------------------
	// AbsoluteSum
	// ------------------------------------------------------------------------

	namespace detail
	{
		template<std::floating_point RealT>
		[[nodiscard]] [[gnu::noinline]] RealT ReduceAbsSumLarge(const RealT* const __restrict x, const std::size_t count) noexcept
		{
			return simd::ReduceAbsSum<RealT, 8>(x, count);
		}
	}	 // namespace detail

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT AbsoluteSum(const RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				if (count < lanes)
					return simd::detail::SubWidthAbsSum(x, count);
#if SIMD_HAS_AVX512F
				if constexpr (lanes >= 8)
				{
					if (count < 4 * lanes)
						return simd::detail::HalfWidthReduceAbsSum<RealT, 1>(x, count);
					if (count > 64 * lanes)
						return detail::ReduceAbsSumLarge(x, count);
					return simd::ReduceAbsSum<RealT, 4>(x, count);
				}
#endif
				if (count < 4 * lanes)
					return simd::ReduceAbsSum<RealT, 1>(x, count);
				if (count > 64 * lanes)
					return detail::ReduceAbsSumLarge(x, count);
				return simd::ReduceAbsSum<RealT, 4>(x, count);
			}
		}
		// LCOV_EXCL_START

		RealT acc = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
			acc += std::abs(x[i]);
		return acc;
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT AbsoluteSum(const RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
				return simd::ReduceAbsSum(x, count, incX);
		}
		// LCOV_EXCL_START

		RealT acc = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
			acc += std::abs(x[i * incX]);
		return acc;
		// LCOV_EXCL_STOP
	}

	// ------------------------------------------------------------------------
	// Swap & Copy
	// ------------------------------------------------------------------------

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Swap(RealT* const __restrict x, RealT* const __restrict y, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		for (std::size_t i = 0; i < count; ++i)
			std::swap(x[i], y[i]);
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Swap(RealT* const __restrict x, RealT* const __restrict y, const std::size_t count, const std::size_t incX, const std::size_t incY) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 0);
		LA_ASSUME(incY > 0);
		LA_ASSUME(incX > 1 || incY > 1);
		for (std::size_t i = 0; i < count; ++i)
			std::swap(x[i * incX], y[i * incY]);
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Copy(RealT* const __restrict dst, const RealT* const __restrict src, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		// LCOV_EXCL_START
		if (std::is_constant_evaluated())
		{
			for (std::size_t i = 0; i < count; ++i)
				dst[i] = src[i];
			return;
		}
		// LCOV_EXCL_STOP

		if constexpr (simd::LaneCount<RealT>() == 1 || !std::is_same_v<RealT, double>)
		{
			if constexpr (std::is_trivially_copyable_v<RealT>)
				std::memcpy(dst, src, count * sizeof(RealT));
			else
			{
				for (std::size_t i = 0; i < count; ++i)
					dst[i] = src[i];
			}
		}
		else
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			if (count < lanes)
			{
				for (std::size_t i = 0; i < count; ++i)
					dst[i] = src[i];
				return;
			}

			IGNORE_WARNING_PUSH()
#if defined(__GNUC__) && !defined(__clang__)
			IGNORE_WARNING("-Warray-bounds")
			IGNORE_WARNING("-Wstringop-overread")
#endif
			constexpr std::size_t memCpyThreshold = std::size_t { 1 } << std::size_t { 10 };
			if (count > memCpyThreshold)
			{
				std::memcpy(dst, src, count * sizeof(RealT));
				return;
			}

			constexpr std::size_t nUnrolls = 2;
			std::size_t i = 0;
			for (; i + nUnrolls * lanes <= count; i += nUnrolls * lanes)
				la::For<nUnrolls>([&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE { simd::StoreUnaligned(dst + i + k * lanes, simd::LoadUnaligned<RealT>(src + i + k * lanes)); });

			for (; i + lanes <= count; i += lanes)
				simd::StoreUnaligned(dst + i, simd::LoadUnaligned<RealT>(src + i));

			if (i < count)
				simd::StoreUnaligned(dst + count - lanes, simd::LoadUnaligned<RealT>(src + count - lanes));
			IGNORE_WARNING_POP()
		}
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Copy(RealT* const __restrict dst, const RealT* const __restrict src, const std::size_t count, const std::size_t incDst, const std::size_t incSrc) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incDst > 0);
		LA_ASSUME(incSrc > 0);
		LA_ASSUME(incDst > 1 || incSrc > 1);
		for (std::size_t i = 0; i < count; ++i)
			dst[i * incDst] = src[i * incSrc];
	}

	// ------------------------------------------------------------------------
	// ScaledMultiplyAdd & ScaledMultiplyAddEqual
	// ------------------------------------------------------------------------

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void ScaledMultiplyAdd(RealT* const __restrict x, const RealT* const __restrict y, const RealT alpha, const RealT beta, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				if (la::IsEqual(beta, RealT { 1 }))
				{
					IGNORE_WARNING_PUSH()
					IGNORE_WARNING("-Wstrict-overflow")
					simd::Axpy(x, y, alpha, count);
					IGNORE_WARNING_POP()
					return;
				}
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				const auto pAlpha = simd::Pack<RealT>::Broadcast(alpha);
				if (la::IsEqual(beta, RealT { 0 }))
				{
					simd::ForEachUnrolled<RealT>(
						count,
						[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
						{
							simd::StoreUnaligned(x + i, pAlpha * simd::LoadUnaligned<RealT>(y + i));
							simd::StoreUnaligned(x + i + lanes, pAlpha * simd::LoadUnaligned<RealT>(y + i + lanes));
							simd::StoreUnaligned(x + i + 2 * lanes, pAlpha * simd::LoadUnaligned<RealT>(y + i + 2 * lanes));
							simd::StoreUnaligned(x + i + 3 * lanes, pAlpha * simd::LoadUnaligned<RealT>(y + i + 3 * lanes));
						},
						[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { simd::StoreUnaligned(x + i, pAlpha * simd::LoadUnaligned<RealT>(y + i)); },
						[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
						{
							if constexpr (simd::LaneCount<double>() >= 8)
								simd::StorePartial(x + start, pAlpha * simd::LoadPartial<RealT>(y + start, rem), rem);
							else
								for (std::size_t j = 0; j < rem; ++j)
									x[start + j] = alpha * y[start + j];
						});
					return;
				}
				const auto pBeta = simd::Pack<RealT>::Broadcast(beta);
				simd::ForEachUnrolled<RealT>(
					count,
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						simd::StoreUnaligned(x + i, simd::Fma(pAlpha, simd::LoadUnaligned<RealT>(y + i), pBeta * simd::LoadUnaligned<RealT>(x + i)));
						simd::StoreUnaligned(x + i + lanes, simd::Fma(pAlpha, simd::LoadUnaligned<RealT>(y + i + lanes), pBeta * simd::LoadUnaligned<RealT>(x + i + lanes)));
						simd::StoreUnaligned(x + i + 2 * lanes, simd::Fma(pAlpha, simd::LoadUnaligned<RealT>(y + i + 2 * lanes), pBeta * simd::LoadUnaligned<RealT>(x + i + 2 * lanes)));
						simd::StoreUnaligned(x + i + 3 * lanes, simd::Fma(pAlpha, simd::LoadUnaligned<RealT>(y + i + 3 * lanes), pBeta * simd::LoadUnaligned<RealT>(x + i + 3 * lanes)));
					},
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{ simd::StoreUnaligned(x + i, simd::Fma(pAlpha, simd::LoadUnaligned<RealT>(y + i), pBeta * simd::LoadUnaligned<RealT>(x + i))); },
					[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
					{
						if constexpr (simd::LaneCount<double>() >= 8)
							simd::StorePartial(x + start, simd::Fma(pAlpha, simd::LoadPartial<RealT>(y + start, rem), pBeta * simd::LoadPartial<RealT>(x + start, rem)), rem);
						else
							for (std::size_t j = 0; j < rem; ++j)
								x[start + j] = beta * x[start + j] + alpha * y[start + j];
					});
				return;
			}
		}
		// LCOV_EXCL_START

		if (la::IsEqual(beta, RealT { 0 }))
		{
			for (std::size_t i = 0; i < count; ++i)
				x[i] = alpha * y[i];
		}
		else
		{
			for (std::size_t i = 0; i < count; ++i)
				x[i] = beta * x[i] + alpha * y[i];
		}
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void ScaledMultiplyAdd(RealT* const __restrict x, const RealT* const __restrict y, const RealT alpha, const RealT beta, const std::size_t count, const std::size_t incX,
													  const std::size_t incY) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 0);
		LA_ASSUME(incY > 0);
		LA_ASSUME(incX > 1 || incY > 1);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				if (la::IsEqual(beta, RealT { 0 }))
					simd::ScaledMultiplyAdd(x, y, alpha, count, incX, incY);
				else
					simd::ScaledMultiplyAdd(x, y, alpha, beta, count, incX, incY);
				return;
			}
		}
		// LCOV_EXCL_START

		if (la::IsEqual(beta, RealT { 0 }))
		{
			for (std::size_t i = 0; i < count; ++i)
				x[i * incX] = alpha * y[i * incY];
		}
		else
		{
			for (std::size_t i = 0; i < count; ++i)
				x[i * incX] = beta * x[i * incX] + alpha * y[i * incY];
		}
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void ScaledMultiplyAddEqual(RealT* const __restrict x, const RealT* const __restrict y, const RealT alpha, const std::size_t count) noexcept
	{
#if !SIMD_HAS_AVX512F
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				simd::Axpy(x, y, alpha, count);
				return;
			}
		}
		// LCOV_EXCL_START
		ScaledMultiplyAdd(x, y, alpha, RealT { 1 }, count);
	}
	// LCOV_EXCL_STOP
#else
		ScaledMultiplyAdd(x, y, alpha, RealT { 1 }, count);
	}
#endif

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void ScaledMultiplyAddEqual(RealT* const __restrict x, const RealT* const __restrict y, const RealT alpha, const std::size_t count, const std::size_t incX,
														   const std::size_t incY) noexcept
	{
		LA_ASSUME(incX > 0);
		LA_ASSUME(incY > 0);
		LA_ASSUME(incX > 1 || incY > 1);
		ScaledMultiplyAdd(x, y, alpha, RealT { 1 }, count, incX, incY);
	}

	// ------------------------------------------------------------------------
	// Scale
	// ------------------------------------------------------------------------

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Scale(RealT* const __restrict x, const RealT alpha, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
#if !SIMD_HAS_AVX512F
				if (count < lanes)
				{
					for (std::size_t i = 0; i < count; ++i)
						x[i] *= alpha;
					return;
				}
				const auto pAlpha = simd::Pack<RealT>::Broadcast(alpha);
				if (count < std::size_t { 4 } * lanes)
				{
					std::size_t i = 0;
					for (; i + lanes <= count; i += lanes)
						simd::StoreUnaligned(x + i, pAlpha * simd::LoadUnaligned<RealT>(x + i));
					for (; i < count; ++i)
						x[i] *= alpha;
					return;
				}
#else
				const auto pAlpha = simd::Pack<RealT>::Broadcast(alpha);
#endif
				constexpr std::size_t step = 4 * lanes;
				const std::size_t vecEnd = count & ~(step - 1);
				std::size_t i = 0;
				for (; i < vecEnd; i += step)
				{
					simd::StoreUnaligned(x + i, pAlpha * simd::LoadUnaligned<RealT>(x + i));
					simd::StoreUnaligned(x + i + lanes, pAlpha * simd::LoadUnaligned<RealT>(x + i + lanes));
					simd::StoreUnaligned(x + i + 2 * lanes, pAlpha * simd::LoadUnaligned<RealT>(x + i + 2 * lanes));
					simd::StoreUnaligned(x + i + 3 * lanes, pAlpha * simd::LoadUnaligned<RealT>(x + i + 3 * lanes));
				}

				for (; i + lanes <= count; i += lanes)
					simd::StoreUnaligned(x + i, pAlpha * simd::LoadUnaligned<RealT>(x + i));
				if constexpr (simd::LaneCount<double>() >= 8)
				{
					if (i < count)
						simd::StorePartial(x + i, pAlpha * simd::LoadPartial<RealT>(x + i, count - i), count - i);
				}
				else
				{
					for (; i < count; ++i)
						x[i] *= alpha;
				}
				return;
			}
		}
		// LCOV_EXCL_START

		for (std::size_t i = 0; i < count; ++i)
			x[i] *= alpha;
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Scale(RealT* const __restrict x, const RealT alpha, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				simd::Scale(x, alpha, count, incX);
				return;
			}
		}
		// LCOV_EXCL_START

		for (std::size_t i = 0; i < count; ++i)
			x[i * incX] *= alpha;
		// LCOV_EXCL_STOP
	}

	// ------------------------------------------------------------------------
	// GivensRotation & ApplyGivensRotation
	// ------------------------------------------------------------------------

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE void GivensRotation(const RealT a, const RealT b, RealT& cosTheta, RealT& sinTheta) noexcept
	{
		if (la::IsEqual(b, RealT { 0 }))
		{
			cosTheta = RealT { 1 };
			sinTheta = RealT { 0 };
			return;
		}
		const RealT r = std::hypot(a, b);
		cosTheta = a / r;
		sinTheta = -b / r;
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void ApplyGivensRotation(RealT& x, RealT& y, const RealT cosTheta, const RealT sinTheta) noexcept
	{
		const RealT temp = cosTheta * x - sinTheta * y;
		y = sinTheta * x + cosTheta * y;
		x = temp;
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void ApplyGivensRotation(RealT* const __restrict x, RealT* const __restrict y, const RealT cosTheta, const RealT sinTheta, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			const auto pC = simd::Pack<RealT>::Broadcast(cosTheta);
			const auto pS = simd::Pack<RealT>::Broadcast(sinTheta);

			simd::ForEachUnrolled<RealT>(
				count,
				[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
				{
					for (std::size_t u = 0; u < 4; ++u)
					{
						const std::size_t offset = i + u * lanes;
						const auto px = simd::LoadUnaligned<RealT>(x + offset);
						const auto py = simd::LoadUnaligned<RealT>(y + offset);
						simd::StoreUnaligned(x + offset, pC * px - pS * py);
						simd::StoreUnaligned(y + offset, pS * px + pC * py);
					}
				},
				[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
				{
					const auto px = simd::LoadUnaligned<RealT>(x + i);
					const auto py = simd::LoadUnaligned<RealT>(y + i);
					simd::StoreUnaligned(x + i, pC * px - pS * py);
					simd::StoreUnaligned(y + i, pS * px + pC * py);
				},
				[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
				{
					for (std::size_t j = 0; j < rem; ++j)
						ApplyGivensRotation(x[start + j], y[start + j], cosTheta, sinTheta);
				});
			return;
		}
		// LCOV_EXCL_START

		for (std::size_t i = 0; i < count; ++i)
			ApplyGivensRotation(x[i], y[i], cosTheta, sinTheta);
	}
	// LCOV_EXCL_STOP

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void ApplyGivensRotation(RealT* const __restrict x, RealT* const __restrict y, const RealT cosTheta, const RealT sinTheta, const std::size_t count,
														const std::size_t incX, const std::size_t incY) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 0);
		LA_ASSUME(incY > 0);
		LA_ASSUME(incX > 1 || incY > 1);
		if (!std::is_constant_evaluated())
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			const auto pC = simd::Pack<RealT>::Broadcast(cosTheta);
			const auto pS = simd::Pack<RealT>::Broadcast(sinTheta);

			simd::ForEachUnrolled<RealT>(
				count,
				[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
				{
					for (std::size_t u = 0; u < 4; ++u)
					{
						const std::size_t idx = i + u * lanes;
						const auto px = simd::LoadStrided(x + idx * incX, incX);
						const auto py = simd::LoadStrided(y + idx * incY, incY);
						simd::StoreStrided(x + idx * incX, incX, pC * px - pS * py);
						simd::StoreStrided(y + idx * incY, incY, pS * px + pC * py);
					}
				},
				[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
				{
					const auto px = simd::LoadStrided(x + i * incX, incX);
					const auto py = simd::LoadStrided(y + i * incY, incY);
					simd::StoreStrided(x + i * incX, incX, pC * px - pS * py);
					simd::StoreStrided(y + i * incY, incY, pS * px + pC * py);
				},
				[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
				{
					for (std::size_t j = 0; j < rem; ++j)
						ApplyGivensRotation(x[(start + j) * incX], y[(start + j) * incY], cosTheta, sinTheta);
				});
			return;
		}
		// LCOV_EXCL_START

		for (std::size_t i = 0; i < count; ++i)
			ApplyGivensRotation(x[i * incX], y[i * incY], cosTheta, sinTheta);
	}
	// LCOV_EXCL_STOP
}	 // namespace la::host::kernel
