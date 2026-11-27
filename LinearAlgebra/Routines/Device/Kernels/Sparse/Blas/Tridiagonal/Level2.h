#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool TridiagonalDot(RealT* const __restrict y, const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
									  const RealT* const __restrict x, const std::size_t n, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept;

	extern template bool TridiagonalDot(float* const __restrict, const float* const __restrict, const float* const __restrict, const float* const __restrict,
										const float* const __restrict, const std::size_t, const MatrixOperation, const float, const float) noexcept;
	extern template bool TridiagonalDot(double* const __restrict, const double* const __restrict, const double* const __restrict, const double* const __restrict,
										const double* const __restrict, const std::size_t, const MatrixOperation, const double, const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool TridiagonalDot(RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict,
											 const RealT* const __restrict, const std::size_t, const MatrixOperation, const RealT, const RealT) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
