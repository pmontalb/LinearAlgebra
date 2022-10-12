
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"

#include "Routines/Vendors/MklWrappers.h"

#include <algorithm>
#include <cstring>
#include <random>

namespace la::routines::host
{
	template<Provider ProviderT, MathDomain DomainT>
	inline void RandUniform(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(buffer.pointer != 0);

		if constexpr (ProviderT == Provider::Mkl)
		{
			la::routines::mkl::RandUniform(buffer, seed);
			return;
		}

		auto* pointer = buffer::GetPointer(buffer);

		std::random_device randomDevice;
		std::mt19937 mersenneEngine { randomDevice() };
		mersenneEngine.seed(seed);

		constexpr auto zero = typename DomainTraits<DomainT>::Type(0);
		constexpr auto one = typename DomainTraits<DomainT>::Type(1);
		std::uniform_real_distribution uniformDistribution { zero, one };
		auto generator = [&uniformDistribution, &mersenneEngine]() { return uniformDistribution(mersenneEngine); };

		std::generate(pointer, pointer + buffer.size, generator);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void RandNormal(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(buffer.pointer != 0);

		if constexpr (ProviderT == Provider::Mkl)
		{
			la::routines::mkl::RandNormal(buffer, seed);
			return;
		}

		auto* pointer = buffer::GetPointer(buffer);

		std::random_device randomDevice;
		std::mt19937 mersenneEngine { randomDevice() };
		mersenneEngine.seed(seed);

		constexpr auto zero = typename DomainTraits<DomainT>::Type(0);
		constexpr auto one = typename DomainTraits<DomainT>::Type(1);
		std::normal_distribution uniformDistribution { zero, one };
		auto generator = [&uniformDistribution, &mersenneEngine]() { return uniformDistribution(mersenneEngine); };

		std::generate(pointer, pointer + buffer.size, generator);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void RandShuffle(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		auto* pointer = buffer::GetPointer(buffer);

		std::random_device randomDevice;
		std::mt19937 mersenneEngine { randomDevice() };
		mersenneEngine.seed(seed);

		std::shuffle(pointer, pointer + buffer.size, mersenneEngine);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void RandShufflePair(buffer::MemoryBuffer<ProviderT, DomainT>& buf1, buffer::MemoryBuffer<ProviderT, DomainT>& buf2, const unsigned seed)
	{
		RandShuffle(buf1, seed);
		RandShuffle(buf2, seed);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void RandShuffleColumns(buffer::MemoryTile<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		auto* pointer = buffer::GetPointer(buffer);

		std::random_device randomDevice;
		std::mt19937 mersenneEngine { randomDevice() };
		mersenneEngine.seed(seed);

		// Fisher-Yates
		for (int j = static_cast<int>(buffer.nCols) - 1; j > 0; j--)
		{
			// Pick a random index from 0 to i
			std::uniform_int_distribution<int> uniformDistribution { 0, j + 1 };

			const auto k = uniformDistribution(mersenneEngine);

			// Swap j-th column with k-th one
			for (size_t i = 0; i < buffer.nRows; ++i)
				std::swap(pointer[i + static_cast<size_t>(j) * buffer.nRows], pointer[i + static_cast<size_t>(k) * buffer.nRows]);
		}
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void RandShuffleColumnsPair(buffer::MemoryTile<ProviderT, DomainT>& buf1, buffer::MemoryTile<ProviderT, DomainT>& buf2, const unsigned seed)
	{
		RandShuffleColumns(buf1, seed);
		RandShuffleColumns(buf2, seed);
	}
}	 // namespace la::routines::host
