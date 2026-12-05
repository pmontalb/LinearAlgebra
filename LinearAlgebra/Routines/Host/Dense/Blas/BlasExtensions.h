#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Routines/Host/Kernels/Transpose.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"

#include <cstddef>

namespace la::routines::host
{
	// A = alpha * op(A) + beta * op(B)
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void AddEqualMatrix(RealT* const __restrict A, const RealT* const __restrict B, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA,
										 const std::size_t ldB, const MatrixOperation opA, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(nRowsA > 0);
		LA_ASSUME(nColsA > 0);
		la::host::kernel::AddEqualMatrix(A, B, nRowsA, nColsA, ldA, ldB, opA, opB, alpha, beta);
	}

	// z[i, j] *= alpha[j]
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void ScaleColumns(RealT* const __restrict z, const RealT* const __restrict alpha, const std::size_t nRows, const std::size_t nCols,
									   const std::size_t ldZ) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(alpha != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		la::host::kernel::ScaleColumns(z, alpha, nRows, nCols, ldZ);
	}

	// z = alpha * x * y
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count,
										  const RealT alpha) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(count > 0);
		la::host::kernel::HadamardProduct<VectorOperation::Set>(z, x, y, count);
		if (la::IsNotEqual(alpha, RealT { 1 }))
			la::host::kernel::Scale(z, alpha, count);
	}

	// z *= alpha * x
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const RealT alpha) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		la::host::kernel::HadamardProduct(z, x, alpha, count);
	}

	// A += alpha * x * y^T
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void KroneckerProduct(RealT* const __restrict A, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t nRows,
										   const std::size_t nCols, const std::size_t ldA, const RealT alpha) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		la::host::kernel::KroneckerProduct(A, x, y, alpha, nRows, nCols, ldA);
	}

	// T[n] += alpha * x[:, n] * y[:, n]^T
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedTransposedKroneckerProduct(RealT* const __restrict T, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes,
															const std::size_t ldT, const std::size_t strideT, const RealT* const __restrict x, const std::size_t ldX,
															const RealT* const __restrict y, const std::size_t ldY, const RealT alpha) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(T != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_ASSUME(nCubes > 0);

		for (std::size_t n = 0; n < nCubes; ++n)
			la::host::kernel::KroneckerProduct(T + n * strideT, x + n * ldX, y + n * ldY, alpha, nRows, nCols, ldT);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void ColumnWiseArgAbsMin(int* const __restrict argMin, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
											  const std::size_t ldA) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(argMin != nullptr);
		LA_ASSUME(A != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		la::host::kernel::ColumnWiseArgAbsMinimum(argMin, A, nRows, nCols, ldA);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void ColumnWiseArgAbsMax(int* const __restrict argMax, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
											  const std::size_t ldA) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(argMax != nullptr);
		LA_ASSUME(A != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		la::host::kernel::ColumnWiseArgAbsMaximum(argMax, A, nRows, nCols, ldA);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Transpose(RealT* const __restrict out, const RealT* const __restrict in, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
									const std::size_t ldIn) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(out != nullptr);
		LA_ASSUME(in != nullptr);
		LA_ASSUME(out != in);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		la::host::kernel::Transpose(out, in, nRows, nCols, ldOut, ldIn);
	}
}	 // namespace la::routines::host
