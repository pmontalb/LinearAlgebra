#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/Provider.h"
#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Routines/Host/Kernels/Transpose.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"

#include <cstddef>

namespace la::routines::host
{
	// A = alpha * op(A) + beta * op(B)
	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void AddEqualMatrix(RealT* const __restrict A, const RealT* const __restrict B, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA,
										 const std::size_t ldB, const MatrixOperation opA, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(A != nullptr && B != nullptr && nRowsA > 0 && nColsA > 0);
		la::host::kernel::AddEqualMatrix(A, B, nRowsA, nColsA, ldA, ldB, opA, opB, alpha, beta);
	}

	// z[i, j] *= alpha[j]
	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void ScaleColumns(RealT* const __restrict z, const RealT* const __restrict alpha, const std::size_t nRows, const std::size_t nCols,
									   const std::size_t ldZ) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(z != nullptr && alpha != nullptr && nRows > 0 && nCols > 0);
		la::host::kernel::ScaleColumns(z, alpha, nRows, nCols, ldZ);
	}

	// z = alpha * x * y
	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count,
										  const RealT alpha) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(z != nullptr && x != nullptr && y != nullptr && count > 0);
		la::host::kernel::HadamardProduct<VectorOperation::Set>(z, x, y, count);
		if (la::IsNotEqual(alpha, RealT { 1 }))
			la::host::kernel::Scale(z, alpha, count);
	}

	// z *= alpha * x
	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const RealT alpha) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(z != nullptr && x != nullptr && count > 0);
		la::host::kernel::HadamardProduct(z, x, alpha, count);
	}

	// A += alpha * x * y^T
	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void KroneckerProduct(RealT* const __restrict A, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t nRows,
										   const std::size_t nCols, const std::size_t ldA, const RealT alpha) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(A != nullptr && x != nullptr && y != nullptr && nRows > 0 && nCols > 0);
		la::host::kernel::KroneckerProduct(A, x, y, alpha, nRows, nCols, ldA);
	}

	// T[n] += alpha * x[:, n] * y[:, n]^T
	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void BatchedTransposedKroneckerProduct(RealT* const __restrict T, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes,
															const std::size_t ldT, const std::size_t strideT, const RealT* const __restrict x, const std::size_t ldX,
															const RealT* const __restrict y, const std::size_t ldY, const RealT alpha) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(T != nullptr && x != nullptr && y != nullptr && nRows > 0 && nCols > 0 && nCubes > 0);

		for (std::size_t n = 0; n < nCubes; ++n)
			la::host::kernel::KroneckerProduct(T + n * strideT, x + n * ldX, y + n * ldY, alpha, nRows, nCols, ldT);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void ColumnWiseArgAbsMin(int* const __restrict argMin, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
											  const std::size_t ldA) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(argMin != nullptr && A != nullptr && nRows > 0 && nCols > 0);
		la::host::kernel::ColumnWiseArgAbsMinimum(argMin, A, nRows, nCols, ldA);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void ColumnWiseArgAbsMax(int* const __restrict argMax, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
											  const std::size_t ldA) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(argMax != nullptr && A != nullptr && nRows > 0 && nCols > 0);
		la::host::kernel::ColumnWiseArgAbsMaximum(argMax, A, nRows, nCols, ldA);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void Transpose(RealT* const __restrict out, const RealT* const __restrict in, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
									const std::size_t ldIn) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(out != nullptr && in != nullptr && out != in && nRows > 0 && nCols > 0);
		la::host::kernel::Transpose(out, in, nRows, nCols, ldOut, ldIn);
	}
}	 // namespace la::routines::host
