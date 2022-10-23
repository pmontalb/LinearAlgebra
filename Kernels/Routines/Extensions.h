
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"

#include "Kernels/CUDA/CubWrappers.h"

#include <algorithm>
#include <cstring>
#include <random>

namespace la::routines::device
{
	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void Sum(typename DomainTraits<DomainT>::Type& sum, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Sum(sum, buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void Min(typename DomainTraits<DomainT>::Type& min, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Min(min, buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void Max(typename DomainTraits<DomainT>::Type& max, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Max(max, buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void MinMax(typename DomainTraits<DomainT>::Type& min, typename DomainTraits<DomainT>::Type& max, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::MinMax(min, max, buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void AbsMin(typename DomainTraits<DomainT>::Type& absMin, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::AbsMin(absMin, buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void AbsMax(typename DomainTraits<DomainT>::Type& absMax, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::AbsMax(absMax, buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void AbsMinMax(typename DomainTraits<DomainT>::Type& absMin, typename DomainTraits<DomainT>::Type& absMax, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::AbsMinMax(absMin, absMax, buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}
}	 // namespace la::routines::host
