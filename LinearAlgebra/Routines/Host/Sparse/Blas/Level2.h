#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level2.h"
#include "Routines/Host/Kernels/Sparse/Sparse.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"

#include <concepts>
#include <cstddef>

namespace la::routines::host
{
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void SparseDot(RealT* const __restrict y, const RealT* const __restrict values, const int* const __restrict colIndices, const int* const __restrict rowPtr,
									const std::size_t nRows, const std::size_t nCols, const RealT* const __restrict x, const MatrixOperation opA, const RealT alpha,
									const RealT beta) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(y != nullptr);
		LA_ASSUME(values != nullptr);
		LA_ASSUME(colIndices != nullptr);
		LA_ASSUME(rowPtr != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		la::host::kernel::CsrSpMv(y, values, colIndices, rowPtr, nRows, nCols, x, opA, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedSparseDot(RealT* const __restrict y, const std::size_t ldY, const RealT* const __restrict values, const int* const __restrict colIndices,
										   const int* const __restrict rowPtr, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes,
										   const RealT* const __restrict x, const std::size_t ldX, const std::size_t strideRows, const std::size_t strideValues,
										   const std::size_t strideX, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(y != nullptr);
		LA_ASSUME(values != nullptr);
		LA_ASSUME(colIndices != nullptr);
		LA_ASSUME(rowPtr != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_ASSUME(nCubes > 0);

		for (std::size_t k = 0; k < nCubes; ++k)
		{
			const std::size_t valOff = (strideRows * strideValues > 0) ? k * strideValues : 0;
			const std::size_t rowOff = (strideRows * strideValues > 0) ? k * strideRows : 0;
			const std::size_t xOff = (strideX > 0) ? k * ldX : 0;
			SparseDot<DomainT>(y + k * ldY, values + valOff, colIndices + valOff, rowPtr + rowOff, nRows, nCols, x + xOff, opB, alpha, beta);
		}
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void TridiagonalDot(RealT* const __restrict y, const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
										 const RealT* const __restrict x, const std::size_t n, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(y != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(n >= 3);

		if constexpr (std::floating_point<RealT>)
		{
			if (opA == MatrixOperation::None && la::IsEqual(alpha, RealT { 1 }) && la::IsEqual(beta, RealT { 0 }))
			{
				la::host::kernel::Dot(y, lower, diag, upper, x, n);
				return;
			}
		}

		const auto* const __restrict lowerDiag = opA == MatrixOperation::None ? lower : (upper - 1);
		const auto* const __restrict upperDiag = opA == MatrixOperation::None ? upper : (lower + 1);

		y[0] = alpha * (diag[0] * x[0] + upperDiag[0] * x[1]) + beta * y[0];
		for (std::size_t i = 1; i < n - 1; ++i)
			y[i] = alpha * (lowerDiag[i] * x[i - 1] + diag[i] * x[i] + upperDiag[i] * x[i + 1]) + beta * y[i];
		y[n - 1] = alpha * (lowerDiag[n - 1] * x[n - 2] + diag[n - 1] * x[n - 1]) + beta * y[n - 1];
	}
}	 // namespace la::routines::host
