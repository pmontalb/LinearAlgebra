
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
	inline void Copy(buffer::MemoryBuffer<ProviderT, DomainT>& dest, const buffer::MemoryBuffer<ProviderT, DomainT>& source)
	{
		static_assert(OnHost<ProviderT>());

		assert(dest.pointer != 0);
		assert(source.pointer != 0);

		if constexpr (ProviderT == Provider::Mkl && DomainT != MathDomain::Int)
		{
			la::routines::mkl::Copy(dest, source);
			return;
		}

		auto* destPointer = buffer::GetPointer(dest);
		const auto* sourcePointer = buffer::GetPointer(source);
		std::copy_n(sourcePointer, dest.size, destPointer);
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void Zero(buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(buffer.pointer != 0);

		auto* pointer = buffer::GetPointer(buffer);
		std::memset(pointer, 0, buffer.TotalSize());
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void Fill(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const typename DomainTraits<DomainT>::Type value) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(buffer.pointer != 0);

		auto* pointer = buffer::GetPointer(buffer);
		std::fill(pointer, pointer + buffer.size, value);
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void Reciprocal(buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(buffer.pointer != 0);

		auto* pointer = buffer::GetPointer(buffer);
		std::for_each(pointer, pointer + buffer.size, [](auto& x)
					  {
						  constexpr auto one = typename DomainTraits<DomainT>::Type(1);
						  x = one / x;
					  });
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void LinSpace(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const typename DomainTraits<DomainT>::Type x0, const typename DomainTraits<DomainT>::Type x1) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(buffer.pointer != 0);

		auto* pointer = buffer::GetPointer(buffer);
		const auto dx = (x1 - x0) / static_cast<decltype(x0)>(buffer.size - 1);
		for (std::size_t i = 0; i < buffer.size; ++i)
			pointer[i] = x0 + static_cast<decltype(dx)>(i) * dx;
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void Eye(buffer::MemoryTile<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		Zero(buffer);

		assert(buffer.pointer != 0);

		constexpr auto one = typename DomainTraits<DomainT>::Type(1);
		auto* pointer = buffer::GetPointer(buffer);
		for (std::size_t i = 0; i < buffer.nRows; ++i)
			pointer[i + i * buffer.nRows] = one;
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void OneUpperTriangular(buffer::MemoryTile<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		Zero(buffer);

		assert(buffer.pointer != 0);

		constexpr auto one = typename DomainTraits<DomainT>::Type(1);
		auto* pointer = buffer::GetPointer(buffer);
		for (std::size_t i = 0; i < buffer.nRows; ++i)
		{
			for (std::size_t j = i; j < buffer.nCols; ++j)
				pointer[i + j * buffer.nRows] = one;
		}
	}
}	 // namespace la::routines::host
