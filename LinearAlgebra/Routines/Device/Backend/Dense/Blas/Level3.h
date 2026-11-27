#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SubMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const RealT* const __restrict C,
								   const std::size_t ldC, const std::size_t m, const std::size_t kDim, const std::size_t n, const MatrixOperation opB, const MatrixOperation opC,
								   const RealT alpha, const RealT beta) noexcept;
	template<typename RealT>
	[[nodiscard]] bool BatchedMultiply(RealT* const __restrict A, const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict B, const std::size_t ldB,
									   const std::size_t strideB, const RealT* const __restrict C, const std::size_t ldC, const std::size_t strideC, const std::size_t m,
									   const std::size_t n, const std::size_t kDim, const std::size_t nCubes, const MatrixOperation opB, const MatrixOperation opC,
									   const RealT alpha, const RealT beta) noexcept;

	extern template bool SubMultiply(float* const __restrict, const std::size_t, const float* const __restrict, const std::size_t, const float* const __restrict,
									 const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const MatrixOperation, const float,
									 const float) noexcept;
	extern template bool SubMultiply(double* const __restrict, const std::size_t, const double* const __restrict, const std::size_t, const double* const __restrict,
									 const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const MatrixOperation, const double,
									 const double) noexcept;

	extern template bool BatchedMultiply(float* const __restrict, const std::size_t, const std::size_t, const float* const __restrict, const std::size_t, const std::size_t,
										 const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										 const std::size_t, const MatrixOperation, const MatrixOperation, const float, const float) noexcept;
	extern template bool BatchedMultiply(double* const __restrict, const std::size_t, const std::size_t, const double* const __restrict, const std::size_t, const std::size_t,
										 const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										 const std::size_t, const MatrixOperation, const MatrixOperation, const double, const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool SubMultiply(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t, const RealT* const __restrict,
										  const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const MatrixOperation, const RealT,
										  const RealT) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool BatchedMultiply(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict, const std::size_t, const std::size_t,
											  const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
											  const std::size_t, const MatrixOperation, const MatrixOperation, const RealT, const RealT) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
