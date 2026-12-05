
#pragma once

#include "Enums/MemoryDomain.h"
#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Utilities/Assert.h"

#include <cstddef>

namespace la::routines::host
{
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Copy(RealT* const __restrict dest, const RealT* const __restrict source, const std::size_t count) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(dest != nullptr);
		LA_ASSUME(source != nullptr);
		LA_ASSUME(count > 0);
		la::host::kernel::Copy(dest, source, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE constexpr void Zero(RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		la::host::kernel::Zero(data, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE constexpr void Fill(RealT* const __restrict data, const RealT value, const std::size_t count) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		la::host::kernel::Fill(data, value, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE constexpr void Reciprocal(RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		la::host::kernel::Reciprocal(data, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE constexpr void LinSpace(RealT* const __restrict data, const RealT x0, const RealT x1, const std::size_t count) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		la::host::kernel::LinSpace(data, x0, x1, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE constexpr void Eye(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);

		for (std::size_t j = 0; j < nCols; ++j)
			la::host::kernel::Zero(data + j * ld, nRows);

		const std::size_t diagLen = nRows < nCols ? nRows : nCols;
		for (std::size_t i = 0; i < diagLen; ++i)
			data[i + i * ld] = RealT { 1 };
	}
}	 // namespace la::routines::host
