#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseDot(RealT* const __restrict y, const std::size_t sizeY, const std::uintptr_t csrHandle, const RealT* const __restrict values,
								 const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRows, const std::size_t nCols,
								 const std::size_t nnz, const RealT* const __restrict x, const std::size_t sizeX, std::uintptr_t& workPtr, std::size_t& workSize,
								 const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept;
	template<typename RealT>
	[[nodiscard]] bool BatchedSparseDot(RealT* const __restrict y, const std::size_t ldY, const std::size_t nRowsY, const RealT* const __restrict values,
										const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRowsA, const std::size_t nColsA,
										const std::size_t nnzPerCube, const std::size_t nCubes, const RealT* const __restrict x, const std::size_t ldX, const std::size_t nRowsX,
										const std::size_t strideRowsA, const std::size_t strideValuesA, const std::size_t strideX, const MatrixOperation opA, const RealT alpha,
										const RealT beta) noexcept;

	extern template bool SparseDot(float* const __restrict, const std::size_t, const std::uintptr_t, const float* const __restrict, const int* const __restrict,
								   const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float* const __restrict, const std::size_t,
								   std::uintptr_t&, std::size_t&, const MatrixOperation, const float, const float) noexcept;
	extern template bool SparseDot(double* const __restrict, const std::size_t, const std::uintptr_t, const double* const __restrict, const int* const __restrict,
								   const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double* const __restrict, const std::size_t,
								   std::uintptr_t&, std::size_t&, const MatrixOperation, const double, const double) noexcept;

	extern template bool BatchedSparseDot(float* const __restrict, const std::size_t, const std::size_t, const float* const __restrict, const int* const __restrict,
										  const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										  const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										  const MatrixOperation, const float, const float) noexcept;
	extern template bool BatchedSparseDot(double* const __restrict, const std::size_t, const std::size_t, const double* const __restrict, const int* const __restrict,
										  const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										  const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										  const MatrixOperation, const double, const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool SparseDot(RealT* const __restrict, const std::size_t, const std::uintptr_t, const RealT* const __restrict, const int* const __restrict,
										const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const RealT* const __restrict, const std::size_t,
										std::uintptr_t&, std::size_t&, const MatrixOperation, const RealT, const RealT) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool BatchedSparseDot(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict, const int* const __restrict,
											   const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
											   const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
											   const MatrixOperation, const RealT, const RealT) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
