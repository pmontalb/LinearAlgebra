
#pragma once

#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool Copy(RealT* const __restrict dest, const RealT* const __restrict source, const std::size_t count) noexcept;

	template<typename RealT>
	[[nodiscard]] bool Zero(RealT* const __restrict data, const std::size_t count) noexcept;

	template<typename RealT>
	[[nodiscard]] bool Fill(RealT* const __restrict data, const RealT value, const std::size_t count) noexcept;

	template<typename RealT>
	[[nodiscard]] bool Reciprocal(RealT* const __restrict data, const std::size_t count) noexcept;

	template<typename RealT>
	[[nodiscard]] bool LinSpace(RealT* const __restrict data, const RealT x0, const RealT x1, const std::size_t count) noexcept;

	template<typename RealT>
	[[nodiscard]] bool Eye(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld) noexcept;

	extern template bool Copy(float* const __restrict, const float* const __restrict, const std::size_t) noexcept;
	extern template bool Copy(double* const __restrict, const double* const __restrict, const std::size_t) noexcept;
	extern template bool Copy(int* const __restrict, const int* const __restrict, const std::size_t) noexcept;
	extern template bool Copy(unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t) noexcept;

	extern template bool Zero(float* const __restrict, const std::size_t) noexcept;
	extern template bool Zero(double* const __restrict, const std::size_t) noexcept;
	extern template bool Zero(int* const __restrict, const std::size_t) noexcept;
	extern template bool Zero(unsigned char* const __restrict, const std::size_t) noexcept;

	extern template bool Fill(float* const __restrict, const float, const std::size_t) noexcept;
	extern template bool Fill(double* const __restrict, const double, const std::size_t) noexcept;
	extern template bool Fill(int* const __restrict, const int, const std::size_t) noexcept;
	extern template bool Fill(unsigned char* const __restrict, const unsigned char, const std::size_t) noexcept;

	extern template bool Reciprocal(float* const __restrict, const std::size_t) noexcept;
	extern template bool Reciprocal(double* const __restrict, const std::size_t) noexcept;
	extern template bool Reciprocal(int* const __restrict, const std::size_t) noexcept;
	extern template bool Reciprocal(unsigned char* const __restrict, const std::size_t) noexcept;

	extern template bool LinSpace(float* const __restrict, const float, const float, const std::size_t) noexcept;
	extern template bool LinSpace(double* const __restrict, const double, const double, const std::size_t) noexcept;
	extern template bool LinSpace(int* const __restrict, const int, const int, const std::size_t) noexcept;
	extern template bool LinSpace(unsigned char* const __restrict, const unsigned char, const unsigned char, const std::size_t) noexcept;

	extern template bool Eye(float* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	extern template bool Eye(double* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	extern template bool Eye(int* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	extern template bool Eye(unsigned char* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool Copy(RealT* const __restrict, const RealT* const __restrict, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool Zero(RealT* const __restrict, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool Fill(RealT* const __restrict, const RealT, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool Reciprocal(RealT* const __restrict, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool LinSpace(RealT* const __restrict, const RealT, const RealT, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool Eye(RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
