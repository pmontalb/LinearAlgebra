
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"

#include <algorithm>
#include <cstring>
#include <random>

namespace la::routines::host
{
	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void Sum(typename DomainTraits<DomainT>::Type& sum, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(buffer.pointer != 0);

		auto* pointer = buffer::GetPointer(buffer);
		constexpr auto zero = typename DomainTraits<DomainT>::Type(0);
		sum = std::accumulate(pointer, pointer + buffer.size, zero);
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void Min(typename DomainTraits<DomainT>::Type& min, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(buffer.pointer != 0);

		auto* pointer = buffer::GetPointer(buffer);
		min = *std::min_element(pointer, pointer + buffer.size);
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void Max(typename DomainTraits<DomainT>::Type& max, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		auto* pointer = buffer::GetPointer(buffer);
		max = *std::max_element(pointer, pointer + buffer.size);
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void MinMax(typename DomainTraits<DomainT>::Type& min, typename DomainTraits<DomainT>::Type& max, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(buffer.pointer != 0);

		auto* pointer = buffer::GetPointer(buffer);
		const auto iter = std::minmax_element(pointer, pointer + buffer.size);
		min = *iter.first;
		max = *iter.second;
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void AbsMin(typename DomainTraits<DomainT>::Type& absMin, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		auto* pointer = buffer::GetPointer(buffer);
		absMin = std::abs(*std::min_element(pointer, pointer + buffer.size, [](const auto x, const auto y) { return std::abs(x) < std::abs(y); }));
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void AbsMax(typename DomainTraits<DomainT>::Type& absMax, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(buffer.pointer != 0);

		auto* pointer = buffer::GetPointer(buffer);
		absMax = std::abs(*std::max_element(pointer, pointer + buffer.size, [](const auto x, const auto y) { return std::abs(x) < std::abs(y); }));
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline void AbsMinMax(typename DomainTraits<DomainT>::Type& absMin, typename DomainTraits<DomainT>::Type& absMax, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(buffer.pointer != 0);

		auto* pointer = buffer::GetPointer(buffer);
		const auto iter = std::minmax_element(pointer, pointer + buffer.size, [](const auto x, const auto y) { return std::abs(x) < std::abs(y); });
		absMin = std::abs(*iter.first);
		absMax = std::abs(*iter.second);
	}
}	 // namespace la::routines::host
