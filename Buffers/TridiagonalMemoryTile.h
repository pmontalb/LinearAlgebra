
#pragma once

#include "MemoryBuffer.h"

namespace la::buffer
{
	/**
	 * Tridiagonal Matrix representation
	 */
	template<Provider ProviderT, MathDomain DomainT>
	class TridiagonalMemoryTile
	{
	public:
		MemoryBuffer<ProviderT, DomainT> lowerDiagonal;
		MemoryBuffer<ProviderT, DomainT> diagonal;
		MemoryBuffer<ProviderT, DomainT> upperDiagonal;
	};
}	 // namespace la::buffer
