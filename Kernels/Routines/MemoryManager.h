
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Impl/Assert.h"

#include "Kernels/CUDA/MemoryManager.h"

namespace la::routines::device
{
	template<Provider ProviderT, MathDomain DomainT>
	inline void Alloc(buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		assert(buffer.pointer == 0x0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Alloc(buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
		assert(buffer.pointer != 0x0);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void Free(buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		assert(buffer.pointer != 0x0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Free(buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();

		buffer.pointer = 0x0;
	}

}	 // namespace la::routines::host
