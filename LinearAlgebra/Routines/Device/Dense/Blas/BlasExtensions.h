#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Device/Backend/Dense/Blas/BlasExtensions.h"
#include "Routines/Device/Kernels/Dense/Blas/BlasExtensions.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdlib>

namespace la::routines::device
{
#define LA_INVOKE_DEVICE_EXT(FUNCTION, ...)                                                                                                                                                            \
	if constexpr (DomainT == MemoryDomain::Device)                                                                                                                                                       \
	{                                                                                                                                                                                                  \
		if (!la::routines::cuda::FUNCTION(__VA_ARGS__))                                                                                                                                                \
			std::abort();                                                                                                                                                                              \
	}                                                                                                                                                                                                  \
	else                                                                                                                                                                                               \
		StaticAssertFail<DomainT>()

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void AddEqualMatrix(RealT* const __restrict A, const RealT* const __restrict B, const std::size_t nRows, const std::size_t nCols, const std::size_t ldA,
										 const std::size_t ldB, const MatrixOperation opA, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_INVOKE_DEVICE_EXT(AddEqualMatrix, A, B, nRows, nCols, ldA, ldB, opA, opB, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void ScaleColumns(RealT* const __restrict z, const RealT* const __restrict alpha, const std::size_t nRows, const std::size_t nCols,
									   const std::size_t ldZ) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(alpha != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_INVOKE_DEVICE_EXT(ScaleColumns, z, alpha, nRows, nCols, ldZ);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count,
										  const RealT alpha) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(count > 0);
		LA_INVOKE_DEVICE_EXT(HadamardProduct, z, x, y, count, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const RealT alpha) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		LA_INVOKE_DEVICE_EXT(HadamardProduct, z, x, count, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void KroneckerProduct(RealT* const __restrict A, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t nRows,
										   const std::size_t nCols, const std::size_t ldA, const RealT alpha) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_INVOKE_DEVICE_EXT(KroneckerProduct, A, x, y, nRows, nCols, ldA, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedTransposedKroneckerProduct(RealT* const __restrict T, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes,
															const std::size_t ldT, const RealT* const __restrict x, const std::size_t ldX, const RealT* const __restrict y,
															const std::size_t ldY, const RealT alpha) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(T != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_ASSUME(nCubes > 0);
		LA_INVOKE_DEVICE_EXT(BatchedTransposedKroneckerProduct, T, nRows, nCols, nCubes, ldT, x, ldX, y, ldY, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void ColumnWiseArgAbsMin(int* const __restrict argMin, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
											  const std::size_t ldA) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(argMin != nullptr);
		LA_ASSUME(A != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_INVOKE_DEVICE_EXT(ColumnWiseArgAbsMin, argMin, A, nRows, nCols, ldA);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void ColumnWiseArgAbsMax(int* const __restrict argMax, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
											  const std::size_t ldA) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(argMax != nullptr);
		LA_ASSUME(A != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_INVOKE_DEVICE_EXT(ColumnWiseArgAbsMax, argMax, A, nRows, nCols, ldA);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Transpose(RealT* const __restrict out, const RealT* const __restrict in, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
									const std::size_t ldIn) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(out != nullptr);
		LA_ASSUME(in != nullptr);
		LA_ASSUME(out != in);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_INVOKE_DEVICE_EXT(Transpose, out, in, nRows, nCols, ldOut, ldIn);
	}

#undef LA_INVOKE_DEVICE_EXT
}	 // namespace la::routines::device
