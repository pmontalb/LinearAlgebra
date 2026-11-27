
#pragma once

#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool RandUniform(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept;

	template<typename RealT>
	[[nodiscard]] bool RandNormal(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept;

	template<typename RealT>
	[[nodiscard]] bool RandShuffle(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept;

	template<typename RealT>
	[[nodiscard]] bool RandShufflePair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t count, const unsigned seed) noexcept;

	template<typename RealT>
	[[nodiscard]] bool RandShuffleColumns(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld, const unsigned seed) noexcept;

	template<typename RealT>
	[[nodiscard]] bool RandShuffleColumnsPair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t nRows1, const std::size_t nRows2,
											  const std::size_t nCols, const std::size_t ld1, const std::size_t ld2, const unsigned seed) noexcept;

	extern template bool RandUniform(float* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandUniform(double* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandUniform(int* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandUniform(unsigned char* const __restrict, const std::size_t, const unsigned) noexcept;

	extern template bool RandNormal(float* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandNormal(double* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandNormal(int* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandNormal(unsigned char* const __restrict, const std::size_t, const unsigned) noexcept;

	extern template bool RandShuffle(float* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandShuffle(double* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandShuffle(int* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandShuffle(unsigned char* const __restrict, const std::size_t, const unsigned) noexcept;

	extern template bool RandShufflePair(float* const __restrict, float* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandShufflePair(double* const __restrict, double* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandShufflePair(int* const __restrict, int* const __restrict, const std::size_t, const unsigned) noexcept;
	extern template bool RandShufflePair(unsigned char* const __restrict, unsigned char* const __restrict, const std::size_t, const unsigned) noexcept;

	extern template bool RandShuffleColumns(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const unsigned) noexcept;
	extern template bool RandShuffleColumns(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const unsigned) noexcept;
	extern template bool RandShuffleColumns(int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const unsigned) noexcept;
	extern template bool RandShuffleColumns(unsigned char* const __restrict, const std::size_t, const std::size_t, const std::size_t, const unsigned) noexcept;

	extern template bool RandShuffleColumnsPair(float* const __restrict, float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
												const std::size_t, const unsigned) noexcept;
	extern template bool RandShuffleColumnsPair(double* const __restrict, double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
												const std::size_t, const unsigned) noexcept;
	extern template bool RandShuffleColumnsPair(int* const __restrict, int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
												const std::size_t, const unsigned) noexcept;
	extern template bool RandShuffleColumnsPair(unsigned char* const __restrict, unsigned char* const __restrict, const std::size_t, const std::size_t, const std::size_t,
												const std::size_t, const std::size_t, const unsigned) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool RandUniform(RealT* const __restrict, const std::size_t, const unsigned) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool RandNormal(RealT* const __restrict, const std::size_t, const unsigned) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool RandShuffle(RealT* const __restrict, const std::size_t, const unsigned) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool RandShufflePair(RealT* const __restrict, RealT* const __restrict, const std::size_t, const unsigned) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool RandShuffleColumns(RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const unsigned) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool RandShuffleColumnsPair(RealT* const __restrict, RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t,
													 const std::size_t, const std::size_t, const unsigned) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
