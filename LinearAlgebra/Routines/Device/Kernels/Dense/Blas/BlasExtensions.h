#pragma once

#include "Dense/Enums/VectorOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool ScaleColumns(RealT* const __restrict z, const RealT* const __restrict alpha, const std::size_t nRows, const std::size_t nCols,
									const std::size_t ldZ) noexcept;
	template<typename RealT>
	[[nodiscard]] bool HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count,
									   const RealT alpha) noexcept;
	template<typename RealT>
	[[nodiscard]] bool HadamardProductStrided(RealT* const __restrict z, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count,
											  const std::size_t strideZ, const std::size_t strideX, const std::size_t strideY, const VectorOperation op) noexcept;
	template<typename RealT>
	[[nodiscard]] bool HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const RealT alpha) noexcept;
	template<typename RealT>
	[[nodiscard]] bool BatchedTransposedKroneckerProduct(RealT* const __restrict T, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes,
														 const std::size_t ldT, const RealT* const __restrict x, const std::size_t ldX, const RealT* const __restrict y,
														 const std::size_t ldY, const RealT alpha) noexcept;
	template<typename RealT>
	[[nodiscard]] bool ColumnWiseArgAbsMin(int* const __restrict argMin, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
										   const std::size_t ldA) noexcept;
	template<typename RealT>
	[[nodiscard]] bool ColumnWiseArgAbsMax(int* const __restrict argMax, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
										   const std::size_t ldA) noexcept;

	extern template bool ScaleColumns(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	extern template bool ScaleColumns(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	extern template bool ScaleColumns(int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	extern template bool ScaleColumns(unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;

	extern template bool HadamardProduct(float* const __restrict, const float* const __restrict, const float* const __restrict, const std::size_t, const float) noexcept;
	extern template bool HadamardProduct(double* const __restrict, const double* const __restrict, const double* const __restrict, const std::size_t, const double) noexcept;
	extern template bool HadamardProduct(int* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const int) noexcept;
	extern template bool HadamardProduct(unsigned char* const __restrict, const unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t,
										 const unsigned char) noexcept;

	extern template bool HadamardProductStrided(float* const __restrict, const float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t,
												const std::size_t, const std::size_t, const VectorOperation) noexcept;
	extern template bool HadamardProductStrided(double* const __restrict, const double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t,
												const std::size_t, const std::size_t, const VectorOperation) noexcept;
	extern template bool HadamardProductStrided(int* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t,
												const std::size_t, const std::size_t, const VectorOperation) noexcept;
	extern template bool HadamardProductStrided(unsigned char* const __restrict, const unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t,
												const std::size_t, const std::size_t, const std::size_t, const VectorOperation) noexcept;

	extern template bool HadamardProduct(float* const __restrict, const float* const __restrict, const std::size_t, const float) noexcept;
	extern template bool HadamardProduct(double* const __restrict, const double* const __restrict, const std::size_t, const double) noexcept;
	extern template bool HadamardProduct(int* const __restrict, const int* const __restrict, const std::size_t, const int) noexcept;
	extern template bool HadamardProduct(unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t, const unsigned char) noexcept;

	extern template bool BatchedTransposedKroneckerProduct(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
														   const float* const __restrict, const std::size_t, const float* const __restrict, const std::size_t,
														   const float) noexcept;
	extern template bool BatchedTransposedKroneckerProduct(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
														   const double* const __restrict, const std::size_t, const double* const __restrict, const std::size_t,
														   const double) noexcept;

	extern template bool ColumnWiseArgAbsMin(int* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	extern template bool ColumnWiseArgAbsMin(int* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;

	extern template bool ColumnWiseArgAbsMax(int* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	extern template bool ColumnWiseArgAbsMax(int* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool ScaleColumns(RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool HadamardProduct(RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict, const std::size_t, const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool HadamardProductStrided(RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t,
													 const std::size_t, const std::size_t, const VectorOperation) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool HadamardProduct(RealT* const __restrict, const RealT* const __restrict, const std::size_t, const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool BatchedTransposedKroneckerProduct(RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
																const RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t,
																const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool ColumnWiseArgAbsMin(int* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool ColumnWiseArgAbsMax(int* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept
	{
		LA_FAIL();
		return false;
	}
}	 // namespace la::routines::cuda

#endif

#ifndef __CUDACC__

#include "Routines/Device/Cuda/CubWrappers.h"
#include "Routines/Device/Kernels/Initializer.h"

#include <cstdlib>

namespace la::device::kernel
{
	template<VectorOperation OpV = VectorOperation::Set, typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count,
										  const std::size_t strideZ = 1, const std::size_t strideX = 1, const std::size_t strideY = 1) noexcept
	{
		LA_ASSUME(count > 0);
		if (!la::routines::cuda::HadamardProductStrided(z, x, y, count, strideZ, strideX, strideY, OpV))
			std::abort();	 // LCOV_EXCL_LINE
	}

	template<typename RealT>
	LA_ALWAYS_INLINE void Zero(RealT* const __restrict data, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!la::routines::cuda::Zero(data, count))
			std::abort();	 // LCOV_EXCL_LINE
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Sum(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		RealT sum {};
		if (!la::routines::cuda::Sum(sum, data, count))
			std::abort();	 // LCOV_EXCL_LINE
		return sum;
	}

	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Sum(const RealT* const __restrict data, const std::size_t count, const std::size_t stride) noexcept
	{
		LA_ASSUME(stride == 1);
		return Sum(data, count);
	}
}	 // namespace la::device::kernel

#endif
