#pragma once

#include "Enums/Provider.h"
#include "Routines/Host/Backend/Sparse/MklCsrHandle.h"
#include "Routines/Host/Kernels/Sparse/Sparse.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

namespace la::routines::host
{
	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void SparseAddEqual(RealT* const __restrict z, const RealT* const __restrict xValues, const int* const __restrict xIndices, const std::size_t nnz,
										 const RealT alpha) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(z != nullptr);
		LA_ASSUME(xValues != nullptr);
		LA_ASSUME(xIndices != nullptr);
		LA_ASSUME(nnz > 0);
		la::host::kernel::SparseAxpy(z, xValues, xIndices, nnz, alpha);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void AllocateCsrHandle(std::uintptr_t& csrHandle, RealT* const values, int* const colIndices, int* const rowPtr, const std::size_t nRows,
											const std::size_t nCols) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(values != nullptr);
		LA_ASSUME(csrHandle == 0x0);

		if constexpr (ProviderT == Provider::Mkl)
			la::routines::host::mkl::AllocateCsrHandle(csrHandle, values, colIndices, rowPtr, nRows, nCols);
	}

	template<Provider ProviderT>
	LA_ALWAYS_INLINE void FreeCsrHandle(std::uintptr_t& csrHandle) noexcept
	{
		static_assert(OnHost<ProviderT>());

		if constexpr (ProviderT == Provider::Mkl)
		{
			LA_ASSUME(csrHandle != 0x0);
			la::routines::host::mkl::FreeCsrHandle(csrHandle);
		}

		csrHandle = 0x0;
	}
}	 // namespace la::routines::host
