#pragma once

#include "Enums/MemoryDomain.h"
#include "Routines/Host/Backend/Sparse/MklCsrHandle.h"
#include "Routines/Host/Kernels/Sparse/Sparse.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

namespace la::routines::host
{
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void SparseAddEqual(RealT* const __restrict z, const RealT* const __restrict xValues, const int* const __restrict xIndices, const std::size_t nnz,
										 const RealT alpha) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(xValues != nullptr);
		LA_ASSUME(xIndices != nullptr);
		LA_ASSUME(nnz > 0);
		la::host::kernel::SparseAxpy(z, xValues, xIndices, nnz, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void AllocateCsrHandle(std::uintptr_t& csrHandle, RealT* const values, int* const colIndices, int* const rowPtr, const std::size_t nRows,
											const std::size_t nCols) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(values != nullptr);
		LA_ASSUME(csrHandle == 0x0);

#ifdef LA_USE_MKL
		la::routines::host::mkl::AllocateCsrHandle(csrHandle, values, colIndices, rowPtr, nRows, nCols);
#else
		(void)colIndices;
		(void)rowPtr;
		(void)nRows;
		(void)nCols;
#endif
	}

	template<MemoryDomain DomainT>
	LA_ALWAYS_INLINE void FreeCsrHandle(std::uintptr_t& csrHandle) noexcept
	{
		static_assert(OnHost<DomainT>());

#ifdef LA_USE_MKL
		LA_ASSUME(csrHandle != 0x0);
		la::routines::host::mkl::FreeCsrHandle(csrHandle);
#endif

		csrHandle = 0x0;
	}
}	 // namespace la::routines::host
