#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <vector>

namespace la::routines::host
{
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void ThomasAlgorithm(RealT* const __restrict out, const std::size_t ldOut, const RealT* const __restrict lower, const RealT* const __restrict diag,
										  const RealT* const __restrict upper, const RealT* const __restrict rhs, const std::size_t ldRhs, RealT* const __restrict workBuffer,
										  const std::size_t nRows, const std::size_t nCols, const MatrixOperation opB) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(out != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(rhs != nullptr);
		LA_ASSUME(workBuffer != nullptr);
		LA_ASSUME(nRows >= 3);
		LA_ASSUME(nCols > 0);

		const RealT* const __restrict lowerDiag = (opB == MatrixOperation::None) ? lower : (upper - 1);
		const RealT* const __restrict upperDiag = (opB == MatrixOperation::None) ? upper : (lower + 1);

		const RealT diagInverse = RealT { 1 } / diag[0];
		workBuffer[0] = upperDiag[0] * diagInverse;
		for (std::size_t i = 1; i < nRows; ++i)
		{
			const RealT m = RealT { 1 } / (diag[i] - lowerDiag[i] * workBuffer[i - 1]);
			workBuffer[i] = upperDiag[i] * m;
		}

		for (std::size_t j = 0; j < nCols; ++j)
		{
			out[0 + j * ldOut] = rhs[0 + j * ldRhs] * diagInverse;
			for (std::size_t i = 1; i < nRows; ++i)
			{
				const RealT m = RealT { 1 } / (diag[i] - lowerDiag[i] * workBuffer[i - 1]);
				out[i + j * ldOut] = (rhs[i + j * ldRhs] - lowerDiag[i] * out[(i - 1) + j * ldOut]) * m;
			}
			for (std::size_t iIter = nRows - 1; iIter != 0; --iIter)
			{
				const std::size_t i = iIter - 1;
				out[i + j * ldOut] -= workBuffer[i] * out[iIter + j * ldOut];
			}
		}
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedTridiagonalSolver(RealT* const __restrict out, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
												   const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
												   const MatrixOperation opB) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(out != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(nRows >= 3);
		LA_ASSUME(nCols > 0);

		std::vector<RealT> workBuffer(nRows);
		const RealT* const __restrict lowerDiag = (opB == MatrixOperation::None) ? lower : (upper - 1);
		const RealT* const __restrict upperDiag = (opB == MatrixOperation::None) ? upper : (lower + 1);

		const RealT diagInverse = RealT { 1 } / diag[0];
		workBuffer[0] = upperDiag[0] * diagInverse;
		for (std::size_t i = 1; i < nRows; ++i)
		{
			const RealT m = RealT { 1 } / (diag[i] - lowerDiag[i] * workBuffer[i - 1]);
			workBuffer[i] = upperDiag[i] * m;
		}

		for (std::size_t j = 0; j < nCols; ++j)
		{
			out[0 + j * ldOut] *= diagInverse;
			for (std::size_t i = 1; i < nRows; ++i)
			{
				const RealT m = RealT { 1 } / (diag[i] - lowerDiag[i] * workBuffer[i - 1]);
				out[i + j * ldOut] = (out[i + j * ldOut] - lowerDiag[i] * out[(i - 1) + j * ldOut]) * m;
			}
			for (std::size_t iIter = nRows - 1; iIter != 0; --iIter)
			{
				const std::size_t i = iIter - 1;
				out[i + j * ldOut] -= workBuffer[i] * out[iIter + j * ldOut];
			}
		}
	}
	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool SparseQrSolve(const RealT* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t,
													  const std::size_t, const RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict,
													  const std::size_t) noexcept
	{
		static_assert(OnHost<DomainT>());
		return false;
	}
}	 // namespace la::routines::host
