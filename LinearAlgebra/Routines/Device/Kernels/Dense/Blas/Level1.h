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
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool Scale(RealT* const __restrict, const std::size_t, const std::size_t, const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
}	 // namespace la::routines::cuda::kernel

#endif

#ifndef __CUDACC__

#include "Routines/Device/Kernels/Initializer.h"
#include "Utilities/Compare.h"

#include <cstdlib>

namespace la::device::kernel
{
	template<typename RealT>
	LA_ALWAYS_INLINE void Copy(RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!la::routines::cuda::Copy(x, y, count))
			std::abort();	 // LCOV_EXCL_LINE
	}

	template<typename RealT>
	LA_ALWAYS_INLINE void ScaledMultiplyAddEqual(RealT* const __restrict x, const RealT* const __restrict y, const RealT alpha, const std::size_t count,
												 const std::size_t strideX = 1, const std::size_t strideY = 1) noexcept
	{
		LA_ASSUME(count > 0);
		if (!la::routines::cuda::kernel::AddEqual(x, y, count, strideX, strideY, alpha))
			std::abort();	 // LCOV_EXCL_LINE
	}

	template<typename RealT>
	LA_ALWAYS_INLINE void Scale(RealT* const __restrict x, const RealT alpha, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		LA_ASSUME(count > 0);
		if (!la::routines::cuda::kernel::Scale(x, count, strideX, alpha))
			std::abort();	 // LCOV_EXCL_LINE
	}

	template<typename RealT>
	LA_ALWAYS_INLINE void ScaledMultiplyAdd(RealT* const __restrict x, const RealT* const __restrict y, const RealT alpha, const RealT beta, const std::size_t count,
											const std::size_t strideX = 1, const std::size_t strideY = 1) noexcept
	{
		LA_ASSUME(count > 0);
		if (la::IsEqual(beta, RealT { 0 }))
		{
			if (strideX == 1 && strideY == 1)
			{
				Copy(x, y, count);
				Scale(x, alpha, count);
			}
			else
			{
				Scale(x, RealT { 0 }, count, strideX);
				ScaledMultiplyAddEqual(x, y, alpha, count, strideX, strideY);
			}
		}
		else
		{
			Scale(x, beta, count, strideX);
			ScaledMultiplyAddEqual(x, y, alpha, count, strideX, strideY);
		}
	}
}	 // namespace la::device::kernel

#endif
