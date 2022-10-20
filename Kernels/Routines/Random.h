
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"

#include "Kernels/CUDA/Random.h"

namespace la::routines::device
{
	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandUniform(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);

		if constexpr (ProviderT == Provider::cuBlas)
			return la::routines::cuda::RandUniform(buffer, seed);
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandNormal(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);

		if constexpr (ProviderT == Provider::cuBlas)
			return la::routines::cuda::RandNormal(buffer, seed);
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandShuffle(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
			return la::routines::cuda::RandShuffle(buffer, seed);
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandShufflePair(buffer::MemoryBuffer<ProviderT, DomainT>& buf1, buffer::MemoryBuffer<ProviderT, DomainT>& buf2, const unsigned seed)
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
			return la::routines::cuda::RandShufflePair(buf1, buf2, seed);
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandShuffleColumns(buffer::MemoryTile<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
			return la::routines::cuda::RandShuffleColumns(buffer, seed);
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandShuffleColumnsPair(buffer::MemoryTile<ProviderT, DomainT>& buf1, buffer::MemoryTile<ProviderT, DomainT>& buf2, const unsigned seed)
	{
		static_assert(OnDevice<ProviderT>());

		if constexpr (ProviderT == Provider::cuBlas)
			return la::routines::cuda::RandShuffleColumnsPair(buf1, buf2, seed);
		else
			StaticAssertFail<ProviderT>();
	}
}	 // namespace la::routines::host
