
#pragma once

#include "MemoryTile.h"

namespace la::buffer
{
	/**
	 * Interleaved Tridiagonal Matrix representation
	 */
	template<Provider ProviderT, MathDomain DomainT>
	class TridiagonalMemoryTile
	{
	public:
		MemoryTile<ProviderT, DomainT> lowerDiagonal{};
		MemoryTile<ProviderT, DomainT> diagonal{};
		MemoryTile<ProviderT, DomainT> upperDiagonal{};
	};
}	 // namespace la::buffer
