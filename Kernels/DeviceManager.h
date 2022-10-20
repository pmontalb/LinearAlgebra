
#pragma once

#include "Enums/Provider.h"
#include "Impl/Assert.h"

#ifdef LA_USE_CUBLAS
	#include "CUDA/DeviceManager.cuh"
#endif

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
