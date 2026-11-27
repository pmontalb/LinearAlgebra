
#pragma once

#include "Enums/Provider.h"
#include "Utilities/Assert.h"

#include "Cuda/DeviceManager.cuh"

namespace la::device
{
	template<Provider ProviderT>
	inline bool Synchronize() noexcept
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
		{
			return cuda::Synchronize();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT>
	inline bool CheckForErrors() noexcept
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
		{
			return cuda::CheckForErrors();
		}
		else
			StaticAssertFail<ProviderT>();
	}
}	 // namespace la::device
