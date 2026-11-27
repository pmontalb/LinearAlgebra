#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool ThomasAlgorithm(RealT* const __restrict out, const std::size_t ldOut, const RealT* const __restrict lower, const RealT* const __restrict diag,
									   const RealT* const __restrict upper, const RealT* const __restrict rhs, const std::size_t ldRhs, RealT* const __restrict workBuffer,
									   const std::size_t nRows, const std::size_t nCols, const MatrixOperation opB) noexcept;

	extern template bool ThomasAlgorithm(float* const __restrict, const std::size_t, const float* const __restrict, const float* const __restrict, const float* const __restrict,
										 const float* const __restrict, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
										 const MatrixOperation) noexcept;
	extern template bool ThomasAlgorithm(double* const __restrict, const std::size_t, const double* const __restrict, const double* const __restrict,
										 const double* const __restrict, const double* const __restrict, const std::size_t, double* const __restrict, const std::size_t,
										 const std::size_t, const MatrixOperation) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool ThomasAlgorithm(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const RealT* const __restrict,
											  const RealT* const __restrict, const RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t,
											  const std::size_t, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
