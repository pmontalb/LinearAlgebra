
#pragma once

#include "MemoryBuffer.h"

namespace la::buffer
{
	template<Provider ProviderT, MathDomain DomainT>
	class SparseMemoryBuffer: public MemoryBuffer<ProviderT, DomainT>
	{
	public:
		std::uintptr_t indices = 0x0;

		constexpr SparseMemoryBuffer() noexcept = default;
		constexpr explicit SparseMemoryBuffer(const std::uintptr_t nonZeroesPointer, const std::size_t nNonZeros_, const std::uintptr_t indices_)
			: MemoryBuffer<ProviderT, DomainT> { nonZeroesPointer, nNonZeros_ }, indices(indices_)
		{
		}
	};
}	 // namespace la::buffer
