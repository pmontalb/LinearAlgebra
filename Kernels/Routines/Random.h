
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"

#include "Kernels/CUDA/Random.h"

namespace la::routines::device
{
	template<Provider ProviderT, MathDomain DomainT>
	inline void RandUniform(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandUniform(buffer, seed))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void RandNormal(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandNormal(buffer, seed))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void RandShuffle(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandShuffle(buffer, seed))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void RandShufflePair(buffer::MemoryBuffer<ProviderT, DomainT>& buf1, buffer::MemoryBuffer<ProviderT, DomainT>& buf2, const unsigned seed)
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandShufflePair(buf1, buf2, seed))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void RandShuffleColumns(buffer::MemoryTile<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandShuffleColumns(buffer, seed))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void RandShuffleColumnsPair(buffer::MemoryTile<ProviderT, DomainT>& buf1, buffer::MemoryTile<ProviderT, DomainT>& buf2, const unsigned seed)
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::RandShuffleColumnsPair(buf1, buf2, seed))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}
}	 // namespace la::routines::host
