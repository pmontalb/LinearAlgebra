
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

		[[nodiscard]] constexpr inline const int* GetIndexPointer() const noexcept
		{
			// NOLINTNEXTLINE
			return reinterpret_cast<const int*>(indices);
		}
		[[nodiscard]] constexpr inline int* GetIndexPointer() noexcept
		{
			// NOLINTNEXTLINE
			return reinterpret_cast<int*>(indices);
		}

		[[nodiscard]] constexpr inline int** GetRefIndexPointer() noexcept
		{
			// NOLINTNEXTLINE
			return reinterpret_cast<int**>(&indices);
		}
	};
}	 // namespace la::buffer
