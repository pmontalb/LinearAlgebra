#pragma once

#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseAddEqual(RealT* const __restrict z, const std::size_t sizeZ, const RealT* const __restrict xValues, const int* const __restrict xIndices,
									  const std::size_t nnz, const RealT alpha) noexcept;

	extern template bool SparseAddEqual(float* const __restrict, const std::size_t, const float* const __restrict, const int* const __restrict, const std::size_t,
										const float) noexcept;
	extern template bool SparseAddEqual(double* const __restrict, const std::size_t, const double* const __restrict, const int* const __restrict, const std::size_t,
										const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool SparseAddEqual(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const int* const __restrict, const std::size_t,
											 const RealT) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
