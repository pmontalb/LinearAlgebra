#pragma once

#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseQrSolve(const RealT* const __restrict values, const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRows,
									 const std::size_t nnz, const RealT* const __restrict b, const std::size_t nCols, const std::size_t ldB, RealT* const __restrict x,
									 const std::size_t ldX) noexcept;

	extern template bool SparseQrSolve(const float* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t,
									   const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t) noexcept;
	extern template bool SparseQrSolve(const double* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t,
									   const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool SparseQrSolve(const RealT* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t,
											const RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
