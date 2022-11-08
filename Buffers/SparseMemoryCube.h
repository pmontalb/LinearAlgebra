
#pragma once

#include "SparseMemoryTile.h"

namespace la::buffer
{
	template<Provider ProviderT, MathDomain DomainT>
	class SparseMemoryCube: public SparseMemoryTile<ProviderT, DomainT>
	{
	public:
		std::size_t nCubes = 0;

		constexpr SparseMemoryCube() noexcept = default;
		constexpr explicit SparseMemoryCube(const std::uintptr_t pointer_, const std::size_t nCubes_, const std::size_t nNonZeros_, const std::uintptr_t nonZeroColumnIndices_,
											const std::uintptr_t nNonZeroRows_, const std::size_t nRows_, const std::size_t nCols_, const std::size_t leadingDimension_) noexcept
			: SparseMemoryTile<ProviderT, DomainT>(pointer_, nNonZeros_ * nCubes_, nonZeroColumnIndices_, nNonZeroRows_, nRows_, nCols_, leadingDimension_), nCubes(nCubes_)
		{
		}

		constexpr explicit SparseMemoryCube(const SparseMemoryTile<ProviderT, DomainT>& tile) noexcept : SparseMemoryTile<ProviderT, DomainT>(tile), nCubes(1) {}
	};

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline SparseMemoryTile<ProviderT, DomainT> ExtractSparseMatrixBufferFromCube(const SparseMemoryCube<ProviderT, DomainT>& rhs, const std::size_t matrix) noexcept
	{
		assert(matrix < rhs.nCubes);
		const auto nonZerosPerCube =  rhs.size / rhs.nCubes;
		return SparseMemoryTile<ProviderT, DomainT>{ rhs.pointer + matrix * nonZerosPerCube * rhs.ElementarySize(),
													  nonZerosPerCube, rhs.nonZeroColumnIndices + matrix * nonZerosPerCube * rhs.ElementarySize(), rhs.nNonZeroRows + (rhs.nRows + 1) * matrix * rhs.ElementarySize(), rhs.nRows, rhs.nCols, rhs.leadingDimension };
	}
}	 // namespace la::buffer
