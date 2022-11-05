
#pragma once

#include "Enums/MathDomain.h"
#include "Enums/Provider.h"

#include <cstdint>

namespace la::buffer
{
	template<typename T>
	[[nodiscard]] inline constexpr std::size_t ElementarySize() noexcept
	{
		return sizeof(T);
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline constexpr std::size_t ElementarySize() noexcept
	{
		switch (DomainT)
		{
			case MathDomain::Double:
				return ElementarySize<DomainTraits<MathDomain::Double>::Type>();
			case MathDomain::Float:
				return ElementarySize<DomainTraits<MathDomain::Float>::Type>();
			case MathDomain::Int:
				return ElementarySize<DomainTraits<MathDomain::Int>::Type>();
			case MathDomain::UnsignedChar:
				return ElementarySize<DomainTraits<MathDomain::UnsignedChar>::Type>();
			default:
				return 0;
		}
	}

	template<Provider ProviderT, MathDomain DomainT>
	struct MemoryBuffer
	{
		std::uintptr_t pointer = 0x0;
		std::size_t size = 0;
		
		[[nodiscard]] std::size_t ElementarySize() const noexcept { return ::la::buffer::ElementarySize<DomainT>(); }
		[[nodiscard]] std::size_t TotalSize() const noexcept { return size * ElementarySize(); }

		[[nodiscard]] constexpr inline const typename DomainTraits<DomainT>::Type* GetPointer() const noexcept
		{
			// NOLINTNEXTLINE
			return reinterpret_cast<const typename DomainTraits<DomainT>::Type*>(pointer);
		}
		[[nodiscard]] constexpr inline typename DomainTraits<DomainT>::Type* GetPointer() noexcept
		{
			// NOLINTNEXTLINE
			return reinterpret_cast<typename DomainTraits<DomainT>::Type*>(pointer);
		}

		[[nodiscard]] constexpr inline typename DomainTraits<DomainT>::Type** GetRefPointer() noexcept
		{
			// NOLINTNEXTLINE
			return reinterpret_cast<typename DomainTraits<DomainT>::Type**>(&pointer);
		}
	};

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline size_t GetElementarySize(const MemoryBuffer<ProviderT, DomainT>& memoryBuffer) noexcept
	{
		return memoryBuffer.ElementarySize();
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline size_t GetTotalSize(const MemoryBuffer<ProviderT, DomainT>& memoryBuffer) noexcept
	{
		return memoryBuffer.TotalSize();
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline const typename DomainTraits<DomainT>::Type* GetPointer(const MemoryBuffer<ProviderT, DomainT>& buffer)
	{
		return buffer.GetPointer();
	}
	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline typename DomainTraits<DomainT>::Type* GetPointer(MemoryBuffer<ProviderT, DomainT>& buffer)
	{
		return buffer.GetPointer();
	}

	template<Provider ProviderT, MathDomain DomainT>
	constexpr inline typename DomainTraits<DomainT>::Type** GetRefPointer(MemoryBuffer<ProviderT, DomainT>& buffer)
	{
		return buffer.GetRefPointer();
	}
}	 // namespace la::buffer
