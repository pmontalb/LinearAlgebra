
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"

#include "Routines/Vendors/MklWrappers.h"
#include "Impl/LeakChecker.h"

#include <algorithm>
#include <cstring>
#include <random>

namespace la::routines::host
{
	template<Provider ProviderT, MathDomain DomainT>
	inline void Alloc(buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());
		assert(buffer.pointer == 0x0);

		if constexpr (ProviderT == Provider::Mkl)
			la::routines::mkl::Alloc(buffer);
		else
		{
			static constexpr std::size_t alignmentBits = { 64 };

			// NOLINTNEXTLINE
			auto err = posix_memalign(reinterpret_cast<void**>(buffer::GetRefPointer(buffer)), alignmentBits, buffer.TotalSize());
#ifdef NDEBUG
			static_cast<void>(err);
#endif
			assert(err == 0);
		}

#ifdef CHECK_LEAKS
		debug::LeakChecker::Instance().Register(buffer.pointer);
#endif

		assert(buffer.pointer != 0x0);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void Free(buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());
		assert(buffer.pointer != 0x0);

#ifdef CHECK_LEAKS
		debug::LeakChecker::Instance().Deregister(buffer.pointer);
#endif

		if constexpr (ProviderT == Provider::Mkl)
		{
			la::routines::mkl::Free(buffer);
			return;
		}

		std::free(buffer::GetPointer(buffer));
		buffer.pointer = 0x0;
	}
}	 // namespace la::routines::host
