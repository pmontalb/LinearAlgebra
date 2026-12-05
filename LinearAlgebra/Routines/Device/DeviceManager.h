
#pragma once

#include "Enums/MemoryDomain.h"
#include "Utilities/Assert.h"

#include "Cuda/DeviceManager.cuh"

namespace la::device
{
	template<MemoryDomain DomainT>
	inline bool Synchronize() noexcept
	{
		static_assert(OnDevice<DomainT>());

		if constexpr (DomainT == MemoryDomain::Device)
		{
			return cuda::Synchronize();
		}
		else
			StaticAssertFail<DomainT>();
	}

	template<MemoryDomain DomainT>
	inline bool CheckForErrors() noexcept
	{
		static_assert(OnDevice<DomainT>());

		if constexpr (DomainT == MemoryDomain::Device)
		{
			return cuda::CheckForErrors();
		}
		else
			StaticAssertFail<DomainT>();
	}
}	 // namespace la::device
