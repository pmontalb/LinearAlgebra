
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"
#include "Utilities.h"

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	using MemoryTile = buffer::MemoryTile<Provider::cuBlas, DomainT>;

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandUniform(buffer::MemoryBuffer<ProviderT, DomainT>&, const unsigned) noexcept;

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandNormal(buffer::MemoryBuffer<ProviderT, DomainT>&, const unsigned) noexcept;

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandShuffle(buffer::MemoryBuffer<ProviderT, DomainT>&, const unsigned) noexcept;

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandShufflePair(buffer::MemoryBuffer<ProviderT, DomainT>&, buffer::MemoryBuffer<ProviderT, DomainT>&, const unsigned);

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandShuffleColumns(buffer::MemoryTile<ProviderT, DomainT>&, const unsigned) noexcept;

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandShuffleColumnsPair(buffer::MemoryTile<ProviderT, DomainT>&, buffer::MemoryTile<ProviderT, DomainT>&, const unsigned);

	#ifdef __CUDACC__
	REGISTER_TEMPLATE(extern, RandUniform, MemoryBuffer, COMMA const unsigned);
	REGISTER_TEMPLATE(extern, RandNormal, MemoryBuffer, COMMA const unsigned);
	REGISTER_TEMPLATE(extern, RandShuffle, MemoryBuffer, COMMA const unsigned);
	REGISTER_TEMPLATE_2(extern, RandShufflePair, MemoryBuffer, MemoryBuffer, COMMA const unsigned);
	REGISTER_TEMPLATE(extern, RandShuffleColumns, MemoryTile, COMMA const unsigned);
	REGISTER_TEMPLATE_2(extern, RandShuffleColumnsPair, MemoryTile, MemoryTile, COMMA const unsigned);
	#endif

}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	using MemoryTile = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandUniform(buffer::MemoryBuffer<ProviderT, DomainT>&, const unsigned) noexcept
	{
		assert(false);
		return false;
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandNormal(buffer::MemoryBuffer<ProviderT, DomainT>&, const unsigned) noexcept
	{
		assert(false);
		return false;
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandShuffle(buffer::MemoryBuffer<ProviderT, DomainT>&, const unsigned) noexcept
	{
		assert(false);
		return false;
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandShufflePair(buffer::MemoryBuffer<ProviderT, DomainT>&, buffer::MemoryBuffer<ProviderT, DomainT>&, const unsigned)
	{
		assert(false);
		return false;
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandShuffleColumns(buffer::MemoryTile<ProviderT, DomainT>&, const unsigned) noexcept
	{
		assert(false);
		return false;
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool RandShuffleColumnsPair(buffer::MemoryTile<ProviderT, DomainT>&, buffer::MemoryTile<ProviderT, DomainT>&, const unsigned)
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
