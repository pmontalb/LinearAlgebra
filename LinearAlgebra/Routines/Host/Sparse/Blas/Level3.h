#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/Provider.h"
#include "Routines/Host/Kernels/Sparse/Sparse.h"
#include "Routines/Host/Sparse/Blas/Level2.h"
#include "Utilities/Assert.h"

#include <cstddef>

namespace la::routines::host
{
	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void SparseMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict values, const int* const __restrict colIndices,
										 const int* const __restrict rowPtr, const std::size_t nRowsB, const std::size_t nColsB, const RealT* const __restrict C,
										 const std::size_t ldC, const std::size_t nColsC, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(values != nullptr);
		LA_ASSUME(colIndices != nullptr);
		LA_ASSUME(rowPtr != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRowsB > 0);
		LA_ASSUME(nColsB > 0);
		LA_ASSUME(nColsC > 0);
		la::host::kernel::CsrSpMm(A, ldA, values, colIndices, rowPtr, nRowsB, nColsB, C, ldC, nColsC, opB, alpha, beta);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void BatchedSparseMultiply(RealT* const __restrict A, const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict values,
												const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRowsB, const std::size_t nColsB,
												const std::size_t nCubes, const RealT* const __restrict C, const std::size_t ldC, const std::size_t strideC,
												const std::size_t nColsC, const std::size_t strideRows, const std::size_t strideValues, const MatrixOperation opB,
												const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(values != nullptr);
		LA_ASSUME(colIndices != nullptr);
		LA_ASSUME(rowPtr != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRowsB > 0);
		LA_ASSUME(nColsB > 0);
		LA_ASSUME(nColsC > 0);
		LA_ASSUME(nCubes > 0);

		for (std::size_t k = 0; k < nCubes; ++k)
		{
			const std::size_t valOff = (strideValues > 0) ? k * strideValues : 0;
			const std::size_t rowOff = (strideValues > 0) ? k * strideRows : 0;
			const std::size_t cOff = (strideC > 0) ? k * strideC : 0;
			SparseMultiply<ProviderT>(A + k * strideA, ldA, values + valOff, colIndices + valOff, rowPtr + rowOff, nRowsB, nColsB, C + cOff, ldC, nColsC, opB, alpha, beta);
		}
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void TridiagonalMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict lower, const RealT* const __restrict diag,
											  const RealT* const __restrict upper, const RealT* const __restrict C, const std::size_t ldC, const std::size_t nRows,
											  const std::size_t nCols, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRows >= 3);
		LA_ASSUME(nCols > 0);

		for (std::size_t j = 0; j < nCols; ++j)
			TridiagonalDot<ProviderT>(A + j * ldA, lower, diag, upper, C + j * ldC, nRows, opB, alpha, beta);
	}
}	 // namespace la::routines::host
