
#pragma once

#include "MemoryTile.h"

namespace la::buffer
{
	template<Provider ProviderT, MathDomain DomainT>
	class MemoryCube: public MemoryTile<ProviderT, DomainT>
	{
	public:
		std::size_t nCubes = 0;

		constexpr MemoryCube() noexcept = default;
		constexpr explicit MemoryCube(const std::uintptr_t pointer_, const std::size_t nRows_, const std::size_t nCols_, const std::size_t nCubes_) noexcept
			: MemoryTile<ProviderT, DomainT>(pointer_, nRows_, nCols_, nRows_, nRows_ * nCols_ * nCubes_), nCubes(nCubes_)
		{
		}

		constexpr explicit MemoryCube(const MemoryTile<ProviderT, DomainT>& tile) noexcept : MemoryTile<ProviderT, DomainT>(tile), nCubes(1) {}
		constexpr explicit MemoryCube(const MemoryBuffer<ProviderT, DomainT>& buffer) noexcept : MemoryTile<ProviderT, DomainT>(buffer), nCubes(1) {}
	};

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline MemoryBuffer<ProviderT, DomainT> ExtractColumnBufferFromCube(const MemoryCube<ProviderT, DomainT>& rhs, const unsigned matrix, const unsigned column) noexcept
	{
		assert(matrix < rhs.nCubes);
		assert(column < rhs.nCols);
		return { rhs.pointer + rhs.nRows * (matrix * rhs.nCols + column) * rhs.ElementarySize(), rhs.nRows, rhs.provider, rhs.mathDomain };
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline MemoryTile<ProviderT, DomainT> ExtractMatrixBufferFromCube(const MemoryCube<ProviderT, DomainT>& rhs, const unsigned matrix) noexcept
	{
		assert(matrix < rhs.nCubes);
		return { rhs.pointer + matrix * rhs.nRows * rhs.nCols * rhs.ElementarySize(), rhs.nRows, rhs.nCols, rhs.nRows, rhs.provider, rhs.mathDomain };
	}
}	 // namespace la::buffer
