
#pragma once

#include "MemoryBuffer.h"

namespace la::buffer
{
	template<Provider ProviderT, MathDomain DomainT>
	class MemoryTile: public MemoryBuffer<ProviderT, DomainT>
	{
	public:
		std::size_t nRows = 0;
		std::size_t nCols = 0;
		std::size_t leadingDimension = 0;

		constexpr MemoryTile() noexcept = default;
		constexpr MemoryTile(const std::uintptr_t pointer_, const std::size_t nRows_, const std::size_t nCols_, const std::size_t leadingDimension_) noexcept
			: MemoryBuffer<ProviderT, DomainT> { pointer_, nRows_ * nCols_ }, nRows(nRows_), nCols(nCols_), leadingDimension(leadingDimension_)
		{
		}

		constexpr MemoryTile(const std::uintptr_t pointer_, const std::size_t nRows_, const std::size_t nCols_) noexcept
			: MemoryTile(pointer_, nRows_, nCols_, nRows_)
		{
		}

		constexpr explicit MemoryTile(const MemoryBuffer<ProviderT, DomainT>& buffer) noexcept : MemoryBuffer<ProviderT, DomainT>(buffer), nRows(buffer.size), nCols(1), leadingDimension(buffer.size) {}

	protected:
		constexpr explicit MemoryTile(const std::uintptr_t pointer_, const std::size_t nRows_, const std::size_t nCols_, const std::size_t leadingDimension_, const std::size_t size_) noexcept
			: MemoryBuffer<ProviderT, DomainT> { pointer_, size_ }, nRows(nRows_), nCols(nCols_), leadingDimension(leadingDimension_)
		{
		}
	};

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline MemoryBuffer<ProviderT, DomainT> ExtractColumnBufferFromMatrix(const MemoryTile<ProviderT, DomainT>& rhs, const std::size_t column) noexcept
	{
		assert(column < rhs.nCols);
		return { rhs.pointer + column * rhs.nRows * rhs.ElementarySize(), rhs.nRows, rhs.provider, rhs.mathDomain };
	}
}	 // namespace la::buffer
