#pragma once

#include "Utilities/Assert.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#ifdef LA_USE_MKL

	#include <mkl.h>

namespace la::routines::host::mkl
{
	inline void Alloc(void*& ptr, const std::size_t bytes) noexcept
	{
		static constexpr int alignmentBytes = 64;
		ptr = mkl_malloc(bytes, alignmentBytes);
	}

	inline void Free(void*& ptr) noexcept
	{
		mkl_free(ptr);
		ptr = nullptr;
	}

	template<typename RealT>
	inline void AllocateCsrHandle(std::uintptr_t& csrHandle, RealT* const values, int* const colIndices, int* const rowPtr, const std::size_t nRows,
								  const std::size_t nCols) noexcept
	{
		sparse_matrix_t sparseA;

		sparse_status_t err = sparse_status_t::SPARSE_STATUS_NOT_INITIALIZED;
		if constexpr (std::is_same_v<RealT, float>)
			err = mkl_sparse_s_create_csr(&sparseA, sparse_index_base_t::SPARSE_INDEX_BASE_ZERO, static_cast<int>(nRows), static_cast<int>(nCols), rowPtr, rowPtr + 1, colIndices,
										  values);
		else if constexpr (std::is_same_v<RealT, double>)
			err = mkl_sparse_d_create_csr(&sparseA, sparse_index_base_t::SPARSE_INDEX_BASE_ZERO, static_cast<int>(nRows), static_cast<int>(nCols), rowPtr, rowPtr + 1, colIndices,
										  values);
		else
			StaticAssertFail<RealT>();

		// NOLINTNEXTLINE
		csrHandle = reinterpret_cast<std::uintptr_t>(sparseA);
		LA_ASSUME(err == sparse_status_t::SPARSE_STATUS_SUCCESS);
	}

	inline void FreeCsrHandle(std::uintptr_t& csrHandle) noexcept
	{
		// NOLINTNEXTLINE
		mkl_sparse_destroy(reinterpret_cast<sparse_matrix_t>(csrHandle));
		csrHandle = 0x0;
	}
}	 // namespace la::routines::host::mkl

#else

namespace la::routines::host::mkl
{
	[[noreturn]] inline void Alloc(void*&, const std::size_t) noexcept
	{
		assert(false);
		std::abort();
	}
	[[noreturn]] inline void Free(void*&) noexcept
	{
		assert(false);
		std::abort();
	}

	template<typename RealT>
	[[noreturn]] inline void AllocateCsrHandle(std::uintptr_t&, RealT*, int*, int*, const std::size_t, const std::size_t) noexcept
	{
		assert(false);
		std::abort();
	}

	[[noreturn]] inline void FreeCsrHandle(std::uintptr_t&) noexcept
	{
		assert(false);
		std::abort();
	}
}	 // namespace la::routines::host::mkl

#endif
