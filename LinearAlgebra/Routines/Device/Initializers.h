
#pragma once

#include "Enums/MemoryDomain.h"
#include "Routines/Device/Kernels/Initializer.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdlib>

namespace la::routines::device
{
	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Copy(RealT* const __restrict dest, const RealT* const __restrict source, const std::size_t count) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(dest != nullptr);
		LA_ASSUME(source != nullptr);
		LA_ASSUME(count > 0);

		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::Copy(dest, source, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Zero(RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::Zero(data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Fill(RealT* const __restrict data, const RealT value, const std::size_t count) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::Fill(data, value, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Reciprocal(RealT* const __restrict data, const std::size_t count) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::Reciprocal(data, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void LinSpace(RealT* const __restrict data, const RealT x0, const RealT x1, const std::size_t count) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::LinSpace(data, x0, x1, count))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Eye(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(data != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);

		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::Eye(data, nRows, nCols, ld))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();
	}
}	 // namespace la::routines::device
