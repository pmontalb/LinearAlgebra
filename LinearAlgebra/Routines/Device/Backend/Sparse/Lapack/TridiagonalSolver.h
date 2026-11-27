#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool TridiagonalLuSolve(RealT* const __restrict out, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
										  const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper, std::uintptr_t& workPtr,
										  std::size_t& workSize, const MatrixOperation opA) noexcept;
	template<typename RealT>
	[[nodiscard]] bool BatchedTridiagonalSolver(RealT* const __restrict out, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
												const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
												std::uintptr_t& workPtr, std::size_t& workSize, const MatrixOperation opA) noexcept;

	extern template bool TridiagonalLuSolve(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float* const __restrict,
											const float* const __restrict, const float* const __restrict, std::uintptr_t&, std::size_t&, const MatrixOperation) noexcept;
	extern template bool TridiagonalLuSolve(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double* const __restrict,
											const double* const __restrict, const double* const __restrict, std::uintptr_t&, std::size_t&, const MatrixOperation) noexcept;

	extern template bool BatchedTridiagonalSolver(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float* const __restrict,
												  const float* const __restrict, const float* const __restrict, std::uintptr_t&, std::size_t&, const MatrixOperation) noexcept;
	extern template bool BatchedTridiagonalSolver(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double* const __restrict,
												  const double* const __restrict, const double* const __restrict, std::uintptr_t&, std::size_t&, const MatrixOperation) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool TridiagonalLuSolve(RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const RealT* const __restrict,
												 const RealT* const __restrict, const RealT* const __restrict, std::uintptr_t&, std::size_t&, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool BatchedTridiagonalSolver(RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const RealT* const __restrict,
													   const RealT* const __restrict, const RealT* const __restrict, std::uintptr_t&, std::size_t&, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
