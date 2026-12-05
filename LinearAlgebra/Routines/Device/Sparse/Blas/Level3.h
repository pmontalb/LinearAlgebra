#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Device/Backend/Sparse/Blas/Level3.h"
#include "Routines/Device/Kernels/Sparse/Blas/Tridiagonal/Level3.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace la::routines::device
{
#define LA_INVOKE_DEVICE_SPARSE_L3(FUNCTION, ...)                                                                                                                                                      \
	if constexpr (DomainT == MemoryDomain::Device)                                                                                                                                                       \
	{                                                                                                                                                                                                  \
		if (!la::routines::cuda::FUNCTION(__VA_ARGS__))                                                                                                                                                \
			std::abort();                                                                                                                                                                              \
	}                                                                                                                                                                                                  \
	else                                                                                                                                                                                               \
		StaticAssertFail<DomainT>()

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void SparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::uintptr_t csrHandle,
										 const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC, const std::size_t ldC, std::uintptr_t& workPtr,
										 std::size_t& workSize, const bool preprocess, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRowsA > 0);
		LA_ASSUME(nColsA > 0);
		LA_ASSUME(nRowsC > 0);
		LA_ASSUME(nColsC > 0);
		LA_INVOKE_DEVICE_SPARSE_L3(SparseMultiply, A, nRowsA, nColsA, ldA, csrHandle, C, nRowsC, nColsC, ldC, workPtr, workSize, preprocess, opB, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedSparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::size_t nCubes,
												const std::uintptr_t csrHandle, const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC,
												const std::size_t ldC, const std::size_t nCubesC, std::uintptr_t& workPtr, std::size_t& workSize, const bool preprocess,
												const std::size_t strideRowsB, const std::size_t strideValuesB, const std::size_t strideC, const MatrixOperation opB,
												const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRowsA > 0);
		LA_ASSUME(nColsA > 0);
		LA_ASSUME(nCubes > 0);
		LA_ASSUME(nRowsC > 0);
		LA_ASSUME(nColsC > 0);
		LA_INVOKE_DEVICE_SPARSE_L3(BatchedSparseMultiply, A, nRowsA, nColsA, ldA, nCubes, csrHandle, C, nRowsC, nColsC, ldC, nCubesC, workPtr, workSize, preprocess, strideRowsB,
								   strideValuesB, strideC, opB, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void TridiagonalMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict lower, const RealT* const __restrict diag,
											  const RealT* const __restrict upper, const RealT* const __restrict C, const std::size_t ldC, const std::size_t nRows,
											  const std::size_t nCols, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRows >= 3);
		LA_ASSUME(nCols > 0);
		LA_INVOKE_DEVICE_SPARSE_L3(TridiagonalMultiply, A, ldA, lower, diag, upper, C, ldC, nRows, nCols, opB, alpha, beta);
	}

#undef LA_INVOKE_DEVICE_SPARSE_L3
}	 // namespace la::routines::device
