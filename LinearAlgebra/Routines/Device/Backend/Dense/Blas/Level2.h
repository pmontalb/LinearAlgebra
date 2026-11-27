#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool Dot(RealT* const __restrict y, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols, const std::size_t ldA,
						   const RealT* const __restrict x, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept;
	template<typename RealT>
	[[nodiscard]] bool BatchedDot(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const std::size_t strideB,
								  const RealT* const __restrict C, const std::size_t strideC, const std::size_t nRowsB, const std::size_t nColsB, const std::size_t nCubes,
								  const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept;

	extern template bool Dot(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float* const __restrict,
							 const MatrixOperation, const float, const float) noexcept;
	extern template bool Dot(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double* const __restrict,
							 const MatrixOperation, const double, const double) noexcept;

	extern template bool BatchedDot(float* const __restrict, const std::size_t, const float* const __restrict, const std::size_t, const std::size_t, const float* const __restrict,
									const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const float, const float) noexcept;
	extern template bool BatchedDot(double* const __restrict, const std::size_t, const double* const __restrict, const std::size_t, const std::size_t,
									const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation,
									const double, const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool Dot(RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const RealT* const __restrict,
								  const MatrixOperation, const RealT, const RealT) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool BatchedDot(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t, const std::size_t,
										 const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation,
										 const RealT, const RealT) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
