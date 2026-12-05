#pragma once

#include "Enums/MemoryDomain.h"
#include "Routines/Device/Backend/Sparse/Blas/Level1.h"
#include "Routines/Device/Backend/Sparse/CuSparseCsrHandle.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace la::routines::device
{
#define LA_INVOKE_DEVICE_SPARSE_L1(FUNCTION, ...)                                                                                                                                                      \
	if constexpr (DomainT == MemoryDomain::Device)                                                                                                                                                       \
	{                                                                                                                                                                                                  \
		if (!la::routines::cuda::FUNCTION(__VA_ARGS__))                                                                                                                                                \
			std::abort();                                                                                                                                                                              \
	}                                                                                                                                                                                                  \
	else                                                                                                                                                                                               \
		StaticAssertFail<DomainT>()

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void SparseAddEqual(RealT* const __restrict z, const std::size_t sizeZ, const RealT* const __restrict xValues, const int* const __restrict xIndices,
										 const std::size_t nnz, const RealT alpha) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(xValues != nullptr);
		LA_ASSUME(xIndices != nullptr);
		LA_ASSUME(sizeZ > 0);
		LA_ASSUME(nnz > 0);
		LA_INVOKE_DEVICE_SPARSE_L1(SparseAddEqual, z, sizeZ, xValues, xIndices, nnz, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void AllocateCsrHandle(std::uintptr_t& csrHandle, const RealT* const __restrict values, const int* const __restrict colIndices,
											const int* const __restrict rowPtr, const std::size_t nRows, const std::size_t nCols, const std::size_t nnz) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(csrHandle == 0);
		LA_ASSUME(values != nullptr);
		LA_ASSUME(colIndices != nullptr);
		LA_ASSUME(rowPtr != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_INVOKE_DEVICE_SPARSE_L1(AllocateCsrHandle, csrHandle, values, colIndices, rowPtr, nRows, nCols, nnz);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void FreeCsrHandle(std::uintptr_t& csrHandle) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(csrHandle != 0);
		LA_INVOKE_DEVICE_SPARSE_L1(FreeCsrHandle<RealT>, csrHandle);
	}

#undef LA_INVOKE_DEVICE_SPARSE_L1
}	 // namespace la::routines::device
