
#pragma once

#include "Enums/Provider.h"
#include "Routines/Device/Kernels/Random.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdlib>

namespace la::routines::device
{
	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandUniform(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(data != nullptr && count > 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandUniform(data, count, seed))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandNormal(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(data != nullptr && count > 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandNormal(data, count, seed))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffle(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(data != nullptr && count > 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandShuffle(data, count, seed))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandShufflePair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t count, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(data1 != nullptr && data2 != nullptr && count > 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandShufflePair(data1, data2, count, seed))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffleColumns(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(data != nullptr && nRows > 0 && nCols > 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandShuffleColumns(data, nRows, nCols, ld, seed))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffleColumnsPair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t nRows1, const std::size_t nRows2,
												 const std::size_t nCols, const std::size_t ld1, const std::size_t ld2, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(data1 != nullptr && data2 != nullptr && nRows1 > 0 && nRows2 > 0 && nCols > 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandShuffleColumnsPair(data1, data2, nRows1, nRows2, nCols, ld1, ld2, seed))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();
	}
}	 // namespace la::routines::device
