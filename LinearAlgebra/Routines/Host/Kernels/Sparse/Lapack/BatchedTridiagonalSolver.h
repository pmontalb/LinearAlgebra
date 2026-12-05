#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Sparse/Lapack/ThomasTridiagonalSolver.h"
#include "Routines/Host/Kernels/Transpose.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include <Simd.h>

#include <concepts>
#include <cstddef>
#include <vector>

namespace la::host::kernel
{
	// Factors nBatches independent tridiagonal systems of size nRows in one SIMD pass with pre-scaled multipliers:
	//   invDiagOut[i]       = 1 / d_tilde[i]
	//   lowerOverDiagOut[i] = lower[i] * invDiagOut[i]
	//   upperOverDiagOut[i] = upper[i] * invDiagOut[i]
	// Input diagonals are column-major (nRows x nBatches). Output diagonals are row-major (nRows x nBatches)
	// transposed via in-register SIMD LoadTranspose so SolveBatchedColumnWise streams contiguously across lanes.
	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void FactorBatched(RealT* const __restrict lowerOverDiagOut, RealT* const __restrict invDiagOut, RealT* const __restrict upperOverDiagOut,
												  const RealT* const __restrict lowerIn, const RealT* const __restrict diagIn, const RealT* const __restrict upperIn,
												  const std::size_t nRows, const std::size_t nBatches, const std::size_t ldLower, const std::size_t ldDiag,
												  const std::size_t ldUpper) noexcept
	{
		LA_ASSUME(lowerOverDiagOut != nullptr);
		LA_ASSUME(invDiagOut != nullptr);
		LA_ASSUME(upperOverDiagOut != nullptr);
		LA_ASSUME(lowerIn != nullptr);
		LA_ASSUME(diagIn != nullptr);
		LA_ASSUME(upperIn != nullptr);
		LA_ASSUME(nRows >= 1);
		LA_ASSUME(nBatches >= 1);

		constexpr std::size_t lanes = simd::LaneCount<RealT>();
		const auto oneVec = simd::Pack<RealT>::Broadcast(RealT { 1 });

		std::size_t k = 0;
		for (; k + lanes <= nBatches; k += lanes)
		{
			// SIMD in-register transpose of the 3 input strips directly into row-major output slots
			LoadTranspose(lowerOverDiagOut + k, lowerIn, k, nRows, ldLower, nBatches);
			LoadTranspose(invDiagOut + k, diagIn, k, nRows, ldDiag, nBatches);
			LoadTranspose(upperOverDiagOut + k, upperIn, k, nRows, ldUpper, nBatches);

			auto invPrevD = oneVec / simd::LoadUnaligned<RealT>(&invDiagOut[k]);
			simd::StoreUnaligned(&invDiagOut[k], invPrevD);
			auto prevUOverD = simd::LoadUnaligned<RealT>(&upperOverDiagOut[k]) * invPrevD;
			simd::StoreUnaligned(&upperOverDiagOut[k], prevUOverD);

			for (std::size_t i = 1; i < nRows; ++i)
			{
				const auto li = simd::LoadUnaligned<RealT>(&lowerOverDiagOut[i * nBatches + k]);
				const auto di = simd::LoadUnaligned<RealT>(&invDiagOut[i * nBatches + k]);
				const auto ui = simd::LoadUnaligned<RealT>(&upperOverDiagOut[i * nBatches + k]);

				const auto newDiag = simd::Fnma(li, prevUOverD, di);
				const auto invD = oneVec / newDiag;
				const auto lOverD = li * invD;
				prevUOverD = ui * invD;

				simd::StoreUnaligned(&invDiagOut[i * nBatches + k], invD);
				simd::StoreUnaligned(&lowerOverDiagOut[i * nBatches + k], lOverD);
				simd::StoreUnaligned(&upperOverDiagOut[i * nBatches + k], prevUOverD);
			}
		}

		for (; k < nBatches; ++k)
		{
			const RealT d0 = diagIn[k * ldDiag];
			LA_ASSUME(la::IsNotEqual(d0, RealT { 0 }));
			RealT invD = RealT { 1 } / d0;
			invDiagOut[k] = invD;
			RealT prevUOverD = upperIn[k * ldUpper] * invD;
			upperOverDiagOut[k] = prevUOverD;

			for (std::size_t i = 1; i < nRows; ++i)
			{
				const RealT li = lowerIn[i + k * ldLower];
				const RealT di = diagIn[i + k * ldDiag];
				const RealT ui = upperIn[i + k * ldUpper];
				const RealT newDiag = di - li * prevUOverD;
				LA_ASSUME(la::IsNotEqual(newDiag, RealT { 0 }));

				invD = RealT { 1 } / newDiag;
				invDiagOut[i * nBatches + k] = invD;
				lowerOverDiagOut[i * nBatches + k] = li * invD;
				prevUOverD = ui * invD;
				upperOverDiagOut[i * nBatches + k] = prevUOverD;
			}
		}
	}

	// Solves nBatches independent tridiagonal systems in-place on column-major X (nRows x nBatches, leading dimension ldX).
	// Uses in-register SIMD LoadTranspose/StoreTranspose and single-FMA backward substitution (no invDiag load in Phase 2).
	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveBatchedColumnWise(RealT* const __restrict X, const RealT* const __restrict lowerOverDiag, const RealT* const __restrict invDiag,
														   const RealT* const __restrict upperOverDiag, RealT* const __restrict scratch, const std::size_t nRows,
														   const std::size_t nBatches, const std::size_t ldX) noexcept
	{
		LA_ASSUME(X != nullptr);
		LA_ASSUME(lowerOverDiag != nullptr);
		LA_ASSUME(invDiag != nullptr);
		LA_ASSUME(upperOverDiag != nullptr);
		LA_ASSUME(scratch != nullptr);
		LA_ASSUME(nRows >= 1);
		LA_ASSUME(nBatches >= 1);
		constexpr std::size_t lanes = simd::LaneCount<RealT>();

		std::size_t k = 0;
		for (; k + lanes <= nBatches; k += lanes)
		{
			LoadTranspose(scratch, X, k, nRows, ldX, lanes);

			// Forward substitution: z_i = b_i * invD_i - lOverD_i * z_{i-1}
			auto zi = simd::LoadUnaligned<RealT>(&scratch[0]) * simd::LoadUnaligned<RealT>(&invDiag[k]);
			simd::StoreUnaligned(&scratch[0], zi);
			for (std::size_t i = 1; i < nRows; ++i)
			{
				const auto rhsScaled = simd::LoadUnaligned<RealT>(&scratch[i * lanes]) * simd::LoadUnaligned<RealT>(&invDiag[i * nBatches + k]);
				const auto lOverD = simd::LoadUnaligned<RealT>(&lowerOverDiag[i * nBatches + k]);
				zi = simd::Fnma(zi, lOverD, rhsScaled);
				simd::StoreUnaligned(&scratch[i * lanes], zi);
			}

			// Backward substitution: x_i = z_i - uOverD_i * x_{i+1} (1 FMA, no invDiag load!)
			auto xi = zi;
			for (std::size_t ip1 = nRows - 1; ip1 > 0; --ip1)
			{
				const std::size_t i = ip1 - 1;
				const auto uOverD = simd::LoadUnaligned<RealT>(&upperOverDiag[i * nBatches + k]);
				xi = simd::Fnma(xi, uOverD, simd::LoadUnaligned<RealT>(&scratch[i * lanes]));
				simd::StoreUnaligned(&scratch[i * lanes], xi);
			}

			StoreTranspose(X, scratch, k, nRows, ldX, lanes);
		}

		// Scalar tail for remaining batches
		for (; k < nBatches; ++k)
		{
			RealT* const __restrict col = &X[k * ldX];
			RealT zi = col[0] * invDiag[k];
			col[0] = zi;
			for (std::size_t i = 1; i < nRows; ++i)
			{
				zi = col[i] * invDiag[i * nBatches + k] - lowerOverDiag[i * nBatches + k] * zi;
				col[i] = zi;
			}

			RealT xi = zi;
			for (std::size_t ip1 = nRows - 1; ip1 > 0; --ip1)
			{
				const std::size_t i = ip1 - 1;
				xi = col[i] - upperOverDiag[i * nBatches + k] * xi;
				col[i] = xi;
			}
		}
	}

	template<typename RealT>
	LA_ALWAYS_INLINE void BatchedTridiagonalSolver(RealT* const __restrict out, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
												   const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
												   const MatrixOperation opB) noexcept
	{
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
}	 // namespace la::host::kernel
