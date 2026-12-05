#pragma once

#include "Enums/MemoryDomain.h"
#include "Routines/Device/Cuda/MemoryManager.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdlib>

namespace la::routines::device
{
	template<MemoryDomain DomainT, typename T>
	LA_ALWAYS_INLINE void Alloc(T*& ptr, const std::size_t count) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(ptr == nullptr);
		LA_ASSUME(count > 0);

		void* raw = nullptr;
		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::Alloc(raw, count * sizeof(T)))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();

		ptr = static_cast<T*>(raw);
		LA_ASSUME(ptr != nullptr);
	}

	template<MemoryDomain DomainT, typename T>
	LA_ALWAYS_INLINE void Free(T*& ptr) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(ptr != nullptr);

		void* raw = ptr;
		if constexpr (DomainT == MemoryDomain::Device)
		{
			if (!la::routines::cuda::Free(raw))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<DomainT>();

		ptr = nullptr;
	}
}	 // namespace la::routines::device
