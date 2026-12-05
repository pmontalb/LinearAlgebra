#pragma once

#include "Enums/Provider.h"
#include "Routines/Device/Cuda/MemoryManager.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdlib>

namespace la::routines::device
{
	template<Provider ProviderT, typename T>
	LA_ALWAYS_INLINE void Alloc(T*& ptr, const std::size_t count) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(ptr == nullptr);
		LA_ASSUME(count > 0);

		void* raw = nullptr;
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Alloc(raw, count * sizeof(T)))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();

		ptr = static_cast<T*>(raw);
		LA_ASSUME(ptr != nullptr);
	}

	template<Provider ProviderT, typename T>
	LA_ALWAYS_INLINE void Free(T*& ptr) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(ptr != nullptr);

		void* raw = ptr;
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Free(raw))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ProviderT>();

		ptr = nullptr;
	}
}	 // namespace la::routines::device
