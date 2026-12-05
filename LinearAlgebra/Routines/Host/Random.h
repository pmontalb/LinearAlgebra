
#pragma once

#include "Enums/MemoryDomain.h"
#include "Utilities/Assert.h"

#include <algorithm>
#include <cstddef>
#include <random>
#include <utility>

namespace la::routines::host
{
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandUniform(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		std::mt19937 mersenneEngine { seed };
		std::uniform_real_distribution<RealT> uniformDistribution { RealT { 0 }, RealT { 1 } };
		for (std::size_t i = 0; i < count; ++i)
			data[i] = uniformDistribution(mersenneEngine);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandNormal(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		std::mt19937 mersenneEngine { seed };
		std::normal_distribution<RealT> normalDistribution { RealT { 0 }, RealT { 1 } };
		for (std::size_t i = 0; i < count; ++i)
			data[i] = normalDistribution(mersenneEngine);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffle(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		std::mt19937 mersenneEngine { seed };
		std::shuffle(data, data + count, mersenneEngine);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandShufflePair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t count, const unsigned seed) noexcept
	{
		RandShuffle<DomainT>(data1, count, seed);
		RandShuffle<DomainT>(data2, count, seed);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffleColumns(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld, const unsigned seed) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);

		std::mt19937 mersenneEngine { seed };

		// Fisher-Yates
		for (std::size_t j = nCols - 1; j > 0; --j)
		{
			std::uniform_int_distribution<std::size_t> uniformDistribution { 0, j };
			const auto k = uniformDistribution(mersenneEngine);
			if (k != j)
			{
				for (std::size_t i = 0; i < nRows; ++i)
					std::swap(data[i + j * ld], data[i + k * ld]);
			}
		}
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffleColumnsPair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t nRows1, const std::size_t nRows2,
												 const std::size_t nCols, const std::size_t ld1, const std::size_t ld2, const unsigned seed) noexcept
	{
		RandShuffleColumns<DomainT>(data1, nRows1, nCols, ld1, seed);
		RandShuffleColumns<DomainT>(data2, nRows2, nCols, ld2, seed);
	}
}	 // namespace la::routines::host
