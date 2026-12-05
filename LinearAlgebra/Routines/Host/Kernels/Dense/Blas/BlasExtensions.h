#pragma once

#include "Dense/Enums/VectorOperation.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Utilities/Assert.h"
#include <Simd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <type_traits>

namespace la::host::kernel
{
	// ------------------------------------------------------------------------
	// HadamardProduct
	// ------------------------------------------------------------------------

	template<VectorOperation OpV = VectorOperation::Set, typename RealT>
	LA_ALWAYS_INLINE constexpr void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				simd::ForEachUnrolled<RealT>(
					count,
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t u = 0; u < 4; ++u)
						{
							const std::size_t off = i + u * lanes;
							const auto px = simd::LoadUnaligned<RealT>(x + off);
							const auto py = simd::LoadUnaligned<RealT>(y + off);
							if constexpr (OpV == VectorOperation::Set)
								simd::StoreUnaligned(z + off, px * py);
							else
								simd::StoreUnaligned(z + off, simd::Fma(px, py, simd::LoadUnaligned<RealT>(z + off)));
						}
					},
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						const auto px = simd::LoadUnaligned<RealT>(x + i);
						const auto py = simd::LoadUnaligned<RealT>(y + i);
						if constexpr (OpV == VectorOperation::Set)
							simd::StoreUnaligned(z + i, px * py);
						else
							simd::StoreUnaligned(z + i, simd::Fma(px, py, simd::LoadUnaligned<RealT>(z + i)));
					},
					[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t j = 0; j < rem; ++j)
						{
							if constexpr (OpV == VectorOperation::Set)
								z[start + j] = x[start + j] * y[start + j];
							else
								z[start + j] += x[start + j] * y[start + j];
						}
					});
				return;
			}
		}

		// LCOV_EXCL_START
		if constexpr (OpV == VectorOperation::Set)
		{
			for (std::size_t i = 0; i < count; ++i)
				z[i] = x[i] * y[i];
		}
		else
		{
			for (std::size_t i = 0; i < count; ++i)
				z[i] += x[i] * y[i];
		}
		// LCOV_EXCL_STOP
	}

	template<VectorOperation OpV = VectorOperation::Set, typename RealT>
	LA_ALWAYS_INLINE constexpr void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count,
								   const std::size_t incZ, const std::size_t incX, const std::size_t incY) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incZ > 0);
		LA_ASSUME(incX > 0);
		LA_ASSUME(incY > 0);
		LA_ASSUME(incZ > 1 || incX > 1 || incY > 1);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				simd::ForEachUnrolled<RealT>(
					count,
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t u = 0; u < 4; ++u)
						{
							const std::size_t idx = i + u * lanes;
							const auto px = simd::LoadStrided(x + idx * incX, incX);
							const auto py = simd::LoadStrided(y + idx * incY, incY);
							if constexpr (OpV == VectorOperation::Set)
								simd::StoreStrided(z + idx * incZ, incZ, px * py);
							else
								simd::StoreStrided(z + idx * incZ, incZ, simd::Fma(px, py, simd::LoadStrided(z + idx * incZ, incZ)));
						}
					},
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						const auto px = simd::LoadStrided(x + i * incX, incX);
						const auto py = simd::LoadStrided(y + i * incY, incY);
						if constexpr (OpV == VectorOperation::Set)
							simd::StoreStrided(z + i * incZ, incZ, px * py);
						else
							simd::StoreStrided(z + i * incZ, incZ, simd::Fma(px, py, simd::LoadStrided(z + i * incZ, incZ)));
					},
					[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t j = 0; j < rem; ++j)
						{
							const std::size_t idx = start + j;
							if constexpr (OpV == VectorOperation::Set)
								z[idx * incZ] = x[idx * incX] * y[idx * incY];
							else
								z[idx * incZ] += x[idx * incX] * y[idx * incY];
						}
					});
				return;
			}
		}
		// LCOV_EXCL_START

		if constexpr (OpV == VectorOperation::Set)
		{
			for (std::size_t i = 0; i < count; ++i)
				z[i * incZ] = x[i * incX] * y[i * incY];
		}
		else
		{
			for (std::size_t i = 0; i < count; ++i)
				z[i * incZ] += x[i * incX] * y[i * incY];
		}
		// LCOV_EXCL_STOP
	}

	// ------------------------------------------------------------------------
	// HadamardProduct (in-place)
	// ------------------------------------------------------------------------

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const RealT alpha, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				const auto pAlpha = simd::Pack<RealT>::Broadcast(alpha);
				simd::ForEachUnrolled<RealT>(
					count,
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t u = 0; u < 4; ++u)
						{
							const std::size_t off = i + u * lanes;
							simd::StoreUnaligned(z + off, simd::LoadUnaligned<RealT>(z + off) * (pAlpha * simd::LoadUnaligned<RealT>(x + off)));
						}
					},
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { simd::StoreUnaligned(z + i, simd::LoadUnaligned<RealT>(z + i) * (pAlpha * simd::LoadUnaligned<RealT>(x + i))); },
					[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t j = 0; j < rem; ++j)
							z[start + j] *= alpha * x[start + j];
					});
				return;
			}
		}
		// LCOV_EXCL_START

		for (std::size_t i = 0; i < count; ++i)
			z[i] *= alpha * x[i];
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const RealT alpha, const std::size_t count,
										  const std::size_t incZ, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incZ > 0);
		LA_ASSUME(incX > 0);
		LA_ASSUME(incZ > 1 || incX > 1);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				const auto pAlpha = simd::Pack<RealT>::Broadcast(alpha);
				simd::ForEachUnrolled<RealT>(
					count,
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t u = 0; u < 4; ++u)
						{
							const std::size_t idx = i + u * lanes;
							simd::StoreStrided(z + idx * incZ, incZ, simd::LoadStrided(z + idx * incZ, incZ) * (pAlpha * simd::LoadStrided(x + idx * incX, incX)));
						}
					},
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{ simd::StoreStrided(z + i * incZ, incZ, simd::LoadStrided(z + i * incZ, incZ) * (pAlpha * simd::LoadStrided(x + i * incX, incX))); },
					[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t j = 0; j < rem; ++j)
							z[(start + j) * incZ] *= alpha * x[(start + j) * incX];
					});
				return;
			}
		}
		// LCOV_EXCL_START

		for (std::size_t i = 0; i < count; ++i)
			z[i * incZ] *= alpha * x[i * incX];
		// LCOV_EXCL_STOP
	}

	// ------------------------------------------------------------------------
	// Zero, Fill, Reciprocal, LinSpace
	// ------------------------------------------------------------------------

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Zero(RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated() && std::is_trivially_copyable_v<RealT>)
		{
			std::memset(x, 0, count * sizeof(RealT));
		}
		// LCOV_EXCL_START
		else
		{
			for (std::size_t i = 0; i < count; ++i)
				x[i] = RealT { 0 };
		}
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Zero(RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		for (std::size_t i = 0; i < count; ++i)
			x[i * incX] = RealT { 0 };
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Fill(RealT* const __restrict x, const RealT value, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				const auto pVal = simd::Pack<RealT>::Broadcast(value);
				simd::ForEachUnrolled<RealT>(
					count,
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t u = 0; u < 4; ++u)
							simd::StoreUnaligned(x + i + u * lanes, pVal);
					},
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { simd::StoreUnaligned(x + i, pVal); },
					[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t j = 0; j < rem; ++j)
							x[start + j] = value;
					});
				return;
			}
		}
		// LCOV_EXCL_START

		for (std::size_t i = 0; i < count; ++i)
			x[i] = value;
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Fill(RealT* const __restrict x, const RealT value, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		for (std::size_t i = 0; i < count; ++i)
			x[i * incX] = value;
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Reciprocal(RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				const auto pOne = simd::Pack<RealT>::Broadcast(RealT { 1 });
				simd::ForEachUnrolled<RealT>(
					count,
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t u = 0; u < 4; ++u)
						{
							const std::size_t off = i + u * lanes;
							simd::StoreUnaligned(x + off, pOne / simd::LoadUnaligned<RealT>(x + off));
						}
					},
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { simd::StoreUnaligned(x + i, pOne / simd::LoadUnaligned<RealT>(x + i)); },
					[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t j = 0; j < rem; ++j)
							x[start + j] = RealT { 1 } / x[start + j];
					});
				return;
			}
		}
		// LCOV_EXCL_START

		for (std::size_t i = 0; i < count; ++i)
			x[i] = RealT { 1 } / x[i];
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Reciprocal(RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				const auto pOne = simd::Pack<RealT>::Broadcast(RealT { 1 });
				simd::ForEachUnrolled<RealT>(
					count,
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t u = 0; u < 4; ++u)
						{
							const std::size_t idx = i + u * lanes;
							simd::StoreStrided(x + idx * incX, incX, pOne / simd::LoadStrided(x + idx * incX, incX));
						}
					},
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { simd::StoreStrided(x + i * incX, incX, pOne / simd::LoadStrided(x + i * incX, incX)); },
					[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t j = 0; j < rem; ++j)
							x[(start + j) * incX] = RealT { 1 } / x[(start + j) * incX];
					});
				return;
			}
		}
		// LCOV_EXCL_START

		for (std::size_t i = 0; i < count; ++i)
			x[i * incX] = RealT { 1 } / x[i * incX];
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void LinSpace(RealT* const __restrict x, const RealT x0, const RealT x1, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (count == 1)
		{
			x[0] = x0;
			return;
		}
		const auto dx = static_cast<RealT>(x1 - x0) / static_cast<RealT>(count - 1);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				std::array<RealT, lanes> laneIdx {};
				for (std::size_t k = 0; k < lanes; ++k)
					laneIdx[k] = static_cast<RealT>(k);
				const auto pLane = simd::LoadUnaligned<RealT>(laneIdx.data());
				const auto pX0 = simd::Pack<RealT>::Broadcast(x0);
				const auto pDx = simd::Pack<RealT>::Broadcast(dx);
				simd::ForEachUnrolled<RealT>(
					count,
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t u = 0; u < 4; ++u)
						{
							const std::size_t off = i + u * lanes;
							const auto pI = simd::Pack<RealT>::Broadcast(static_cast<RealT>(off)) + pLane;
							simd::StoreUnaligned(x + off, simd::Fma(pI, pDx, pX0));
						}
					},
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						const auto pI = simd::Pack<RealT>::Broadcast(static_cast<RealT>(i)) + pLane;
						simd::StoreUnaligned(x + i, simd::Fma(pI, pDx, pX0));
					},
					[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t j = 0; j < rem; ++j)
							x[start + j] = x0 + static_cast<RealT>(start + j) * dx;
					});
				return;
			}
		}
		// LCOV_EXCL_START
		for (std::size_t i = 0; i < count; ++i)
			x[i] = x0 + static_cast<RealT>(i) * dx;
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void LinSpace(RealT* const __restrict x, const RealT x0, const RealT x1, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		if (count == 1)
		{
			x[0] = x0;
			return;
		}
		const auto dx = static_cast<RealT>(x1 - x0) / static_cast<RealT>(count - 1);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				std::array<RealT, lanes> laneIdx {};
				for (std::size_t k = 0; k < lanes; ++k)
					laneIdx[k] = static_cast<RealT>(k);
				const auto pLane = simd::LoadUnaligned<RealT>(laneIdx.data());
				const auto pX0 = simd::Pack<RealT>::Broadcast(x0);
				const auto pDx = simd::Pack<RealT>::Broadcast(dx);
				simd::ForEachUnrolled<RealT>(
					count,
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t u = 0; u < 4; ++u)
						{
							const std::size_t off = i + u * lanes;
							const auto pI = simd::Pack<RealT>::Broadcast(static_cast<RealT>(off)) + pLane;
							simd::StoreStrided(x + off * incX, incX, simd::Fma(pI, pDx, pX0));
						}
					},
					[&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
					{
						const auto pI = simd::Pack<RealT>::Broadcast(static_cast<RealT>(i)) + pLane;
						simd::StoreStrided(x + i * incX, incX, simd::Fma(pI, pDx, pX0));
					},
					[&](const std::size_t start, const std::size_t rem) LA_NOEXCEPT_ALWAYS_INLINE
					{
						for (std::size_t j = 0; j < rem; ++j)
							x[(start + j) * incX] = x0 + static_cast<RealT>(start + j) * dx;
					});
				return;
			}
		}
		// LCOV_EXCL_START
		for (std::size_t i = 0; i < count; ++i)
			x[i * incX] = x0 + static_cast<RealT>(i) * dx;
		// LCOV_EXCL_STOP
	}

	// ------------------------------------------------------------------------
	// Reductions
	// ------------------------------------------------------------------------

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Sum(const RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(count <= static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(RealT));
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
#if SIMD_HAS_AVX512F
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				if constexpr (lanes >= 8)
				{
					if (count < 4 * lanes)
						return simd::detail::HalfWidthReduceSum<RealT, 1>(x, count);
				}
#endif
				return simd::ReduceSum(x, count);
			}
		}
		// LCOV_EXCL_START

		RealT acc = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
			acc += x[i];
		return acc;
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Sum(const RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
				return simd::ReduceSum(x, count, incX);
		}
		// LCOV_EXCL_START

		RealT acc = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
			acc += x[i * incX];
		return acc;
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Minimum(const RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
				return simd::ReduceMin(x, count);
		}
		// LCOV_EXCL_START
		RealT minVal = x[0];
		for (std::size_t i = 1; i < count; ++i)
			minVal = std::min(minVal, x[i]);
		return minVal;
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Minimum(const RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		RealT minVal = x[0];
		for (std::size_t i = 1; i < count; ++i)
			minVal = std::min(minVal, x[i * incX]);
		return minVal;
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Maximum(const RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
				return simd::ReduceMax(x, count);
		}
		// LCOV_EXCL_START
		RealT maxVal = x[0];
		for (std::size_t i = 1; i < count; ++i)
			maxVal = std::max(maxVal, x[i]);
		return maxVal;
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Maximum(const RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		RealT maxVal = x[0];
		for (std::size_t i = 1; i < count; ++i)
			maxVal = std::max(maxVal, x[i * incX]);
		return maxVal;
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT AbsoluteMinimum(const RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
				return simd::ReduceAbsMin(x, count);
		}
		// LCOV_EXCL_START
		RealT minVal = static_cast<RealT>(std::abs(x[0]));
		for (std::size_t i = 1; i < count; ++i)
			minVal = std::min(minVal, static_cast<RealT>(std::abs(x[i])));
		return minVal;
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT AbsoluteMinimum(const RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		RealT minVal = static_cast<RealT>(std::abs(x[0]));
		for (std::size_t i = 1; i < count; ++i)
			minVal = std::min(minVal, static_cast<RealT>(std::abs(x[i * incX])));
		return minVal;
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT AbsoluteMaximum(const RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
				return simd::ReduceAbsMax(x, count);
		}
		// LCOV_EXCL_START
		RealT maxVal = static_cast<RealT>(std::abs(x[0]));
		for (std::size_t i = 1; i < count; ++i)
			maxVal = std::max(maxVal, static_cast<RealT>(std::abs(x[i])));
		return maxVal;
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT AbsoluteMaximum(const RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		if (x == nullptr)
		// LCOV_EXCL_START
		{
			LA_FAIL();
			return RealT { 0 };
		}
		// LCOV_EXCL_STOP
		RealT maxVal = static_cast<RealT>(std::abs(x[0]));
		for (std::size_t i = 1; i < count; ++i)
			maxVal = std::max(maxVal, static_cast<RealT>(std::abs(x[i * incX])));
		return maxVal;
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr int AbsoluteMinimumIndex(const RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
				return static_cast<int>(simd::ArgMinAbs(x, count));
		}
		// LCOV_EXCL_START
		std::size_t bestIdx = 0;
		auto bestVal = std::abs(x[0]);
		for (std::size_t i = 1; i < count; ++i)
		{
			const auto v = std::abs(x[i]);
			if (v < bestVal)
			{
				bestVal = v;
				bestIdx = i;
			}
		}
		return static_cast<int>(bestIdx);
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr int AbsoluteMinimumIndex(const RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX >= 1);
		if (incX == 1)
			return AbsoluteMinimumIndex(x, count);
		std::size_t bestIdx = 0;
		auto bestVal = std::abs(x[0]);
		for (std::size_t i = 1; i < count; ++i)
		{
			const auto v = std::abs(x[i * incX]);
			if (v < bestVal)
			{
				bestVal = v;
				bestIdx = i;
			}
		}
		return static_cast<int>(bestIdx);
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr int AbsoluteMaximumIndex(const RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
				return static_cast<int>(simd::ArgMaxAbs(x, count));
		}
		// LCOV_EXCL_START
		std::size_t bestIdx = 0;
		auto bestVal = std::abs(x[0]);
		for (std::size_t i = 1; i < count; ++i)
		{
			const auto v = std::abs(x[i]);
			if (v > bestVal)
			{
				bestVal = v;
				bestIdx = i;
			}
		}
		return static_cast<int>(bestIdx);
		// LCOV_EXCL_STOP
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr int AbsoluteMaximumIndex(const RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX >= 1);
		if (incX == 1)
			return AbsoluteMaximumIndex(x, count);
		std::size_t bestIdx = 0;
		auto bestVal = std::abs(x[0]);
		for (std::size_t i = 1; i < count; ++i)
		{
			const auto v = std::abs(x[i * incX]);
			if (v > bestVal)
			{
				bestVal = v;
				bestIdx = i;
			}
		}
		return static_cast<int>(bestIdx);
	}

	// ------------------------------------------------------------------------
	// Matrix Extensions (Column-Major)
	// ------------------------------------------------------------------------

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void ScaleColumns(RealT* const __restrict z, const RealT* const __restrict alpha, const std::size_t nRows, const std::size_t nCols,
												   const std::size_t ldZ) noexcept
	{
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		for (std::size_t j = 0; j < nCols; ++j)
			Scale(z + j * ldZ, alpha[j], nRows);
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void KroneckerProduct(RealT* const __restrict A, const RealT* const __restrict x, const RealT* const __restrict y, const RealT alpha,
													   const std::size_t nRows, const std::size_t nCols, const std::size_t ldA) noexcept
	{
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		for (std::size_t j = 0; j < nCols; ++j)
			ScaledMultiplyAddEqual(A + j * ldA, x, alpha * y[j], nRows);
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void AddEqualMatrix(RealT* const __restrict A, const RealT* const __restrict B, const std::size_t nRowsA, const std::size_t nColsA,
													 const std::size_t ldA, const std::size_t ldB, const MatrixOperation opA, const MatrixOperation opB, const RealT alpha,
													 const RealT beta) noexcept
	{
		LA_ASSUME(nRowsA > 0);
		LA_ASSUME(nColsA > 0);
		if (opA == MatrixOperation::None && opB == MatrixOperation::None)
		{
			for (std::size_t j = 0; j < nColsA; ++j)
			{
				RealT* colA = A + j * ldA;
				const RealT* colB = B + j * ldB;
				if (la::IsNotEqual(alpha, RealT { 1 }))
					Scale(colA, alpha, nRowsA);
				if (la::IsNotEqual(beta, RealT { 0 }))
					ScaledMultiplyAddEqual(colA, colB, beta, nRowsA);
			}
			return;
		}
		if (opA == MatrixOperation::None)
		{
			for (std::size_t j = 0; j < nColsA; ++j)
				for (std::size_t i = 0; i < nRowsA; ++i)
					A[i + j * ldA] = alpha * A[i + j * ldA] + beta * B[j + i * ldB];
		}
		else if (opB == MatrixOperation::None)
		{
			for (std::size_t j = 0; j < nColsA; ++j)
				for (std::size_t i = 0; i < nRowsA; ++i)
					A[i + j * ldA] = alpha * A[i + j * ldA] + beta * B[i + j * ldB];
		}
		else
		{
			for (std::size_t j = 0; j < nColsA; ++j)
				for (std::size_t i = 0; i < nRowsA; ++i)
					A[i + j * ldA] = alpha * A[i + j * ldA] + beta * B[j + i * ldB];
		}
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void ColumnWiseArgAbsMinimum(int* const __restrict out, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
															  const std::size_t ldA) noexcept
	{
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		for (std::size_t j = 0; j < nCols; ++j)
			out[j] = AbsoluteMinimumIndex(A + j * ldA, nRows) + 1;
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void ColumnWiseArgAbsMaximum(int* const __restrict out, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
															  const std::size_t ldA) noexcept
	{
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		for (std::size_t j = 0; j < nCols; ++j)
			out[j] = AbsoluteMaximumIndex(A + j * ldA, nRows) + 1;
	}

	template<typename RealT>
	LA_ALWAYS_INLINE constexpr void Eye(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);

		for (std::size_t j = 0; j < nCols; ++j)
			Zero(data + j * ld, nRows);

		const std::size_t diagLen = nRows < nCols ? nRows : nCols;
		for (std::size_t i = 0; i < diagLen; ++i)
			data[i + i * ld] = RealT { 1 };
	}

	template<typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count,
										  const RealT alpha) noexcept
	{
		LA_ASSUME(z != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(count > 0);
		HadamardProduct<VectorOperation::Set>(z, x, y, count);
		if (la::IsNotEqual(alpha, RealT { 1 }))
			Scale(z, alpha, count);
	}

	template<typename RealT>
	LA_ALWAYS_INLINE void BatchedTransposedKroneckerProduct(RealT* const __restrict T, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes,
															const std::size_t ldT, const std::size_t strideT, const RealT* const __restrict x, const std::size_t ldX,
															const RealT* const __restrict y, const std::size_t ldY, const RealT alpha) noexcept
	{
		LA_ASSUME(T != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_ASSUME(nCubes > 0);

		for (std::size_t n = 0; n < nCubes; ++n)
			KroneckerProduct(T + n * strideT, x + n * ldX, y + n * ldY, alpha, nRows, nCols, ldT);
	}
}	 // namespace la::host::kernel
