#pragma once

#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda::kernel
{
	template<typename RealT>
	[[nodiscard]] bool AddEqual(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const std::size_t strideZ, const std::size_t strideX,
								const RealT alpha) noexcept;
	template<typename RealT>
	[[nodiscard]] bool Scale(RealT* const __restrict z, const std::size_t count, const std::size_t strideZ, const RealT alpha) noexcept;

	extern template bool AddEqual(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float) noexcept;
	extern template bool AddEqual(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double) noexcept;
	extern template bool AddEqual(int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const int) noexcept;
	extern template bool AddEqual(unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t, const std::size_t, const std::size_t,
								  const unsigned char) noexcept;

	extern template bool Scale(float* const __restrict, const std::size_t, const std::size_t, const float) noexcept;
	extern template bool Scale(double* const __restrict, const std::size_t, const std::size_t, const double) noexcept;
	extern template bool Scale(int* const __restrict, const std::size_t, const std::size_t, const int) noexcept;
	extern template bool Scale(unsigned char* const __restrict, const std::size_t, const std::size_t, const unsigned char) noexcept;
}	 // namespace la::routines::cuda::kernel

#else

namespace la::routines::cuda::kernel
{
	template<typename RealT>
	[[nodiscard]] inline bool AddEqual(RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const RealT) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool Scale(RealT* const __restrict, const std::size_t, const std::size_t, const RealT) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda::kernel

#endif
