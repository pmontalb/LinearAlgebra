#pragma once

#include "Enums/MemoryDomain.h"
#include "Backend/Sparse/MklCsrHandle.h"
#include "Utilities/Assert.h"
#include "Utilities/LeakChecker.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace la::routines::host
{
	template<MemoryDomain DomainT, typename T>
	LA_ALWAYS_INLINE void Alloc(T*& ptr, const std::size_t count) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(ptr == nullptr);
		LA_ASSUME(count > 0);

		void* raw = nullptr;
		const std::size_t bytes = count * sizeof(T);
#ifdef LA_USE_MKL
		la::routines::host::mkl::Alloc(raw, bytes);
#else
		static constexpr std::size_t alignmentBytes = 64;
		const int err = posix_memalign(&raw, alignmentBytes, bytes);
		LA_ASSUME(err == 0);
#endif

		ptr = static_cast<T*>(raw);

#ifdef CHECK_LEAKS
		// NOLINTNEXTLINE
		debug::LeakChecker::Instance().Register(reinterpret_cast<std::uintptr_t>(ptr));
#endif

		LA_ASSUME(ptr != nullptr);
	}

	template<MemoryDomain DomainT, typename T>
	LA_ALWAYS_INLINE void Free(T*& ptr) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(ptr != nullptr);

#ifdef CHECK_LEAKS
		// NOLINTNEXTLINE
		debug::LeakChecker::Instance().Deregister(reinterpret_cast<std::uintptr_t>(ptr));
#endif

#ifdef LA_USE_MKL
		void* raw = ptr;
		la::routines::host::mkl::Free(raw);
#else
		std::free(ptr);
#endif

		ptr = nullptr;
	}
}	 // namespace la::routines::host
