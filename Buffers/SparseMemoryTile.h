
#pragma once

#include "MemoryBuffer.h"

namespace la::buffer
{
	/**
	 * CSR Matrix representation
	 */
	template<Provider ProviderT, MathDomain DomainT>
	class SparseMemoryTile: public MemoryBuffer<ProviderT, DomainT>
	{
	public:
		std::uintptr_t nonZeroColumnIndices = 0x0;
		std::uintptr_t nNonZeroRows = 0x0;
		std::size_t nRows = 0;
		std::size_t nCols = 0;
		std::size_t leadingDimension = 0;

		/* 3rd party LA provider use sparse matrix handle */
		std::uintptr_t thirdPartyHandle = 0x0;

		SparseMemoryTile() noexcept = default;

		constexpr explicit SparseMemoryTile(const std::uintptr_t pointer_, const std::size_t nNonZeros_, const std::uintptr_t nonZeroColumnIndices_, const std::uintptr_t nNonZeroRows_,
											const std::size_t nRows_, const std::size_t nCols_, const std::size_t leadingDimension_)
			: MemoryBuffer<ProviderT, DomainT> { pointer_, nNonZeros_ },
			  nonZeroColumnIndices(nonZeroColumnIndices_),
			  nNonZeroRows(nNonZeroRows_),
			  nRows(nRows_),
			  nCols(nCols_),
			  leadingDimension(leadingDimension_)
		{
		}

		constexpr explicit SparseMemoryTile(const std::uintptr_t pointer_, const std::size_t nNonZeros_, const std::uintptr_t nonZeroColumnIndices_, const std::uintptr_t nNonZeroRows_,
											const std::size_t nRows_, const std::size_t nCols_)
			: MemoryBuffer<ProviderT, DomainT> { pointer_, nNonZeros_ },
			  nonZeroColumnIndices(nonZeroColumnIndices_),
			  nNonZeroRows(nNonZeroRows_),
			  nRows(nRows_),
			  nCols(nCols_),
			  leadingDimension(nRows_)
		{
		}

		[[nodiscard]] constexpr inline const int* GetNonZeroColumnIndicesPointer() const noexcept
		{
			// NOLINTNEXTLINE
			return reinterpret_cast<const int*>(nonZeroColumnIndices);
		}
		[[nodiscard]] constexpr inline int* GetNonZeroColumnIndicesPointer() noexcept
		{
			// NOLINTNEXTLINE
			return reinterpret_cast<int*>(nonZeroColumnIndices);
		}

		[[nodiscard]] constexpr inline const int* GetNonZeroRowsPointer() const noexcept
		{
			// NOLINTNEXTLINE
			return reinterpret_cast<const int*>(nNonZeroRows);
		}
		[[nodiscard]] constexpr inline int* GetNonZeroRowsPointer() noexcept
		{
			// NOLINTNEXTLINE
			return reinterpret_cast<int*>(nNonZeroRows);
		}
	};
}	 // namespace la::buffer
