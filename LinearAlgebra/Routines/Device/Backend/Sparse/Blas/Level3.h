#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::uintptr_t csrHandle,
									  const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC, const std::size_t ldC, std::uintptr_t& workPtr,
									  std::size_t& workSize, const bool preprocess, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept;
	template<typename RealT>
	[[nodiscard]] bool BatchedSparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::size_t nCubes,
											 const std::uintptr_t csrHandle, const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC,
											 const std::size_t ldC, const std::size_t nCubesC, std::uintptr_t& workPtr, std::size_t& workSize, const bool preprocess,
											 const std::size_t strideRowsB, const std::size_t strideValuesB, const std::size_t strideC, const MatrixOperation opB,
											 const RealT alpha, const RealT beta) noexcept;

	extern template bool SparseMultiply(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t, const float* const __restrict,
										const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&, std::size_t&, const bool, const MatrixOperation, const float,
										const float) noexcept;
	extern template bool SparseMultiply(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t, const double* const __restrict,
										const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&, std::size_t&, const bool, const MatrixOperation, const double,
										const double) noexcept;

	extern template bool BatchedSparseMultiply(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t,
											   const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&,
											   std::size_t&, const bool, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const float,
											   const float) noexcept;
	extern template bool BatchedSparseMultiply(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t,
											   const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&,
											   std::size_t&, const bool, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const double,
											   const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool SparseMultiply(RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t,
											 const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&, std::size_t&, const bool,
											 const MatrixOperation, const RealT, const RealT) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool BatchedSparseMultiply(RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t,
													const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&,
													std::size_t&, const bool, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const RealT,
													const RealT) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
