#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool AddEqualMatrix(RealT* const __restrict A, const RealT* const __restrict B, const std::size_t nRows, const std::size_t nCols, const std::size_t ldA,
									  const std::size_t ldB, const MatrixOperation opA, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept;
	template<typename RealT>
	[[nodiscard]] bool KroneckerProduct(RealT* const __restrict A, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t nRows,
										const std::size_t nCols, const std::size_t ldA, const RealT alpha) noexcept;
	template<typename RealT>
	[[nodiscard]] bool Transpose(RealT* const __restrict out, const RealT* const __restrict in, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
								 const std::size_t ldIn) noexcept;

	extern template bool AddEqualMatrix(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										const MatrixOperation, const MatrixOperation, const float, const float) noexcept;
	extern template bool AddEqualMatrix(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										const MatrixOperation, const MatrixOperation, const double, const double) noexcept;

	extern template bool KroneckerProduct(float* const __restrict, const float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t,
										  const std::size_t, const float) noexcept;
	extern template bool KroneckerProduct(double* const __restrict, const double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t,
										  const std::size_t, const double) noexcept;

	extern template bool Transpose(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t) noexcept;
	extern template bool Transpose(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool AddEqualMatrix(RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
											 const MatrixOperation, const MatrixOperation, const RealT, const RealT) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool KroneckerProduct(RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t,
											   const std::size_t, const RealT) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool Transpose(RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t,
										const std::size_t) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
