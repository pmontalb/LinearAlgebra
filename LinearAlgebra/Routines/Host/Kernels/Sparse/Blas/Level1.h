#pragma once

#include <Simd.h>
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include "Utilities/CompileTimeFor.h"

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace la::host::kernel
{
	// ------------------------------------------------------------------------
	// Sparse Level 1: z[indices[i]] += alpha * values[i]
	// ------------------------------------------------------------------------

	template<typename RealT>
		requires (std::floating_point<RealT> || std::is_arithmetic_v<RealT>)
	LA_ALWAYS_INLINE constexpr void SparseAxpy(RealT* const __restrict z, const RealT* const __restrict values, const int* const __restrict indices, const std::size_t nnz,
												 const RealT alpha) noexcept
	{
		if (nnz == 0 || la::IsEqual(alpha, RealT { 0 }))
			return;

		std::size_t i = 0;
#if SIMD_HAS_AVX512F
		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT> && simd::LaneCount<RealT>() > 1)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				using PackT = simd::Pack<RealT, lanes>;
				const PackT vAlpha = PackT::Broadcast(alpha);
				for (; i + lanes <= nnz; i += lanes)
				{
					const PackT vZ = simd::Gather<RealT, lanes>(z, indices + i);
					const PackT vX = PackT::LoadUnaligned(values + i);
					const PackT vOut = simd::Fma(vAlpha, vX, vZ);
					simd::Scatter<RealT, lanes>(z, indices + i, vOut);
				}
			}
		}
#else
		constexpr std::size_t unroll = 4;
		for (; i + unroll <= nnz; i += unroll)
		{
			std::array<std::size_t, unroll> idx {};
			std::array<RealT, unroll> zVal {};
			std::array<RealT, unroll> xVal {};

			la::For<unroll>(
				[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
				{
					idx[k] = static_cast<std::size_t>(indices[i + k]);
					zVal[k] = z[idx[k]];
					xVal[k] = values[i + k];
				});
			la::For<unroll>(
				[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
				{
					z[idx[k]] = zVal[k] + alpha * xVal[k];
				});
		}
#endif
		for (; i < nnz; ++i)
			z[static_cast<std::size_t>(indices[i])] += alpha * values[i];
	}
}	 // namespace la::host::kernel
