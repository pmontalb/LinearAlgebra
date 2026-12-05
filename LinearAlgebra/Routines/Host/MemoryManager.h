#pragma once

#include "Enums/Provider.h"
#include "Backend/Sparse/MklCsrHandle.h"
#include "Utilities/Assert.h"
#include "Utilities/LeakChecker.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace la::routines::host
{
	template<Provider ProviderT, typename T>
	LA_ALWAYS_INLINE void Alloc(T*& ptr, const std::size_t count) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(ptr == nullptr);
		LA_ASSUME(count > 0);

		void* raw = nullptr;
		const std::size_t bytes = count * sizeof(T);
		if constexpr (ProviderT == Provider::Mkl)
		{
			la::routines::host::mkl::Alloc(raw, bytes);
		}
		else
		{
			static constexpr std::size_t alignmentBytes = 64;
			const int err = posix_memalign(&raw, alignmentBytes, bytes);
			LA_ASSUME(err == 0);
		}

		ptr = static_cast<T*>(raw);

#ifdef CHECK_LEAKS
		// NOLINTNEXTLINE
		debug::LeakChecker::Instance().Register(reinterpret_cast<std::uintptr_t>(ptr));
#endif

		LA_ASSUME(ptr != nullptr);
	}

	template<Provider ProviderT, typename T>
	LA_ALWAYS_INLINE void Free(T*& ptr) noexcept
	{
		static_assert(OnHost<ProviderT>());
		LA_ASSUME(ptr != nullptr);

#ifdef CHECK_LEAKS
		// NOLINTNEXTLINE
		debug::LeakChecker::Instance().Deregister(reinterpret_cast<std::uintptr_t>(ptr));
#endif

		if constexpr (ProviderT == Provider::Mkl)
		{
			void* raw = ptr;
			la::routines::host::mkl::Free(raw);
		}
		else
		{
			std::free(ptr);
		}

		ptr = nullptr;
	}
}	 // namespace la::routines::host
