#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Device/Backend/Sparse/Blas/Level2.h"
#include "Routines/Device/Kernels/Sparse/Blas/Tridiagonal/Level2.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace la::routines::device
{
#define LA_INVOKE_DEVICE_SPARSE_L2(FUNCTION, ...)                                                                                                                                                      \
	if constexpr (DomainT == MemoryDomain::Device)                                                                                                                                                       \
	{                                                                                                                                                                                                  \
		if (!la::routines::cuda::FUNCTION(__VA_ARGS__))                                                                                                                                                \
			std::abort();                                                                                                                                                                              \
	}                                                                                                                                                                                                  \
	else                                                                                                                                                                                               \
		StaticAssertFail<DomainT>()

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void SparseDot(RealT* const __restrict y, const std::size_t sizeY, const std::uintptr_t csrHandle, const RealT* const __restrict values,
									const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRows, const std::size_t nCols,
									const std::size_t nnz, const RealT* const __restrict x, const std::size_t sizeX, std::uintptr_t& workPtr, std::size_t& workSize,
									const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(y != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(sizeY > 0);
		LA_ASSUME(sizeX > 0);
		LA_INVOKE_DEVICE_SPARSE_L2(SparseDot, y, sizeY, csrHandle, values, colIndices, rowPtr, nRows, nCols, nnz, x, sizeX, workPtr, workSize, opA, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedSparseDot(RealT* const __restrict y, const std::size_t ldY, const std::size_t nRowsY, const RealT* const __restrict values,
										   const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRowsA, const std::size_t nColsA,
										   const std::size_t nnzPerCube, const std::size_t nCubes, const RealT* const __restrict x, const std::size_t ldX, const std::size_t nRowsX,
										   const std::size_t strideRowsA, const std::size_t strideValuesA, const std::size_t strideX, const MatrixOperation opB, const RealT alpha,
										   const RealT beta) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(y != nullptr);
		LA_ASSUME(values != nullptr);
		LA_ASSUME(colIndices != nullptr);
		LA_ASSUME(rowPtr != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(nRowsA > 0);
		LA_ASSUME(nColsA > 0);
		LA_ASSUME(nCubes > 0);
		LA_INVOKE_DEVICE_SPARSE_L2(BatchedSparseDot, y, ldY, nRowsY, values, colIndices, rowPtr, nRowsA, nColsA, nnzPerCube, nCubes, x, ldX, nRowsX, strideRowsA, strideValuesA,
								   strideX, opB, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void TridiagonalDot(RealT* const __restrict y, const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
										 const RealT* const __restrict x, const std::size_t n, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(y != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(n >= 3);
		LA_INVOKE_DEVICE_SPARSE_L2(TridiagonalDot, y, lower, diag, upper, x, n, opA, alpha, beta);
	}

#undef LA_INVOKE_DEVICE_SPARSE_L2
}	 // namespace la::routines::device
