
#pragma once

#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool Sum(RealT& sum, const RealT* const __restrict data, const std::size_t count) noexcept;

	template<typename RealT>
	[[nodiscard]] bool Min(RealT& min, const RealT* const __restrict data, const std::size_t count) noexcept;

	template<typename RealT>
	[[nodiscard]] bool Max(RealT& max, const RealT* const __restrict data, const std::size_t count) noexcept;

	template<typename RealT>
	[[nodiscard]] bool AbsMin(RealT& absMin, const RealT* const __restrict data, const std::size_t count) noexcept;

	template<typename RealT>
	[[nodiscard]] bool AbsMax(RealT& absMax, const RealT* const __restrict data, const std::size_t count) noexcept;

	extern template bool Sum(float&, const float* const __restrict, const std::size_t) noexcept;
	extern template bool Sum(double&, const double* const __restrict, const std::size_t) noexcept;
	extern template bool Sum(int&, const int* const __restrict, const std::size_t) noexcept;
	extern template bool Sum(unsigned char&, const unsigned char* const __restrict, const std::size_t) noexcept;

	extern template bool Min(float&, const float* const __restrict, const std::size_t) noexcept;
	extern template bool Min(double&, const double* const __restrict, const std::size_t) noexcept;
	extern template bool Min(int&, const int* const __restrict, const std::size_t) noexcept;
	extern template bool Min(unsigned char&, const unsigned char* const __restrict, const std::size_t) noexcept;

	extern template bool Max(float&, const float* const __restrict, const std::size_t) noexcept;
	extern template bool Max(double&, const double* const __restrict, const std::size_t) noexcept;
	extern template bool Max(int&, const int* const __restrict, const std::size_t) noexcept;
	extern template bool Max(unsigned char&, const unsigned char* const __restrict, const std::size_t) noexcept;

	extern template bool AbsMin(float&, const float* const __restrict, const std::size_t) noexcept;
	extern template bool AbsMin(double&, const double* const __restrict, const std::size_t) noexcept;
	extern template bool AbsMin(int&, const int* const __restrict, const std::size_t) noexcept;
	extern template bool AbsMin(unsigned char&, const unsigned char* const __restrict, const std::size_t) noexcept;

	extern template bool AbsMax(float&, const float* const __restrict, const std::size_t) noexcept;
	extern template bool AbsMax(double&, const double* const __restrict, const std::size_t) noexcept;
	extern template bool AbsMax(int&, const int* const __restrict, const std::size_t) noexcept;
	extern template bool AbsMax(unsigned char&, const unsigned char* const __restrict, const std::size_t) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool Sum(RealT&, const RealT* const __restrict, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool Min(RealT&, const RealT* const __restrict, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool Max(RealT&, const RealT* const __restrict, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool AbsMin(RealT&, const RealT* const __restrict, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool AbsMax(RealT&, const RealT* const __restrict, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
