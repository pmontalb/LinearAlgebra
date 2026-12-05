#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool TridiagonalMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict lower, const RealT* const __restrict diag,
										   const RealT* const __restrict upper, const RealT* const __restrict C, const std::size_t ldC, const std::size_t nRows,
										   const std::size_t nCols, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept;

	extern template bool TridiagonalMultiply(float* const __restrict, const std::size_t, const float* const __restrict, const float* const __restrict,
											 const float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t,
											 const MatrixOperation, const float, const float) noexcept;
	extern template bool TridiagonalMultiply(double* const __restrict, const std::size_t, const double* const __restrict, const double* const __restrict,
											 const double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t,
											 const MatrixOperation, const double, const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool TridiagonalMultiply(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const RealT* const __restrict,
												  const RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t,
												  const MatrixOperation, const RealT, const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
}	 // namespace la::routines::cuda

#endif

#ifndef __CUDACC__

#include <cstdlib>

namespace la::device::kernel
{
	template<bool Add = false, typename RealT>
	LA_ALWAYS_INLINE void Multiply(RealT* const __restrict C, const std::size_t ldC, const RealT* const __restrict lower, const RealT* const __restrict diag,
								   const RealT* const __restrict upper, const RealT* const __restrict B, const std::size_t ldB, const std::size_t nRows,
								   const std::size_t nCols) noexcept
	{
		constexpr auto alpha = RealT { 1 };
		constexpr auto beta = Add ? RealT { 1 } : RealT { 0 };
		if (!la::routines::cuda::TridiagonalMultiply(C, ldC, lower, diag, upper, B, ldB, nRows, nCols, MatrixOperation::NoOp, alpha, beta))
			std::abort();	 // LCOV_EXCL_LINE
	}
}	 // namespace la::device::kernel

#endif
