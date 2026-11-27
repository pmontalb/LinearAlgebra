#pragma once

#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool AllocateCsrHandle(std::uintptr_t& csrHandle, const RealT* const __restrict values, const int* const __restrict colIndices,
										 const int* const __restrict rowPtr, const std::size_t nRows, const std::size_t nCols, const std::size_t nnz) noexcept;
	template<typename RealT>
	[[nodiscard]] bool FreeCsrHandle(std::uintptr_t& csrHandle) noexcept;

	extern template bool AllocateCsrHandle(std::uintptr_t&, const float* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t,
										   const std::size_t, const std::size_t) noexcept;
	extern template bool AllocateCsrHandle(std::uintptr_t&, const double* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t,
										   const std::size_t, const std::size_t) noexcept;

	extern template bool FreeCsrHandle<float>(std::uintptr_t&) noexcept;
	extern template bool FreeCsrHandle<double>(std::uintptr_t&) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool AllocateCsrHandle(std::uintptr_t&, const RealT* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t,
												const std::size_t, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool FreeCsrHandle(std::uintptr_t&) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
