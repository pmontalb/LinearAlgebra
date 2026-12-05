#pragma once

#include "Enums/MemoryDomain.h"
#include "Routines/Device/Cuda/MemoryManager.h"
#include "Routines/Host/MemoryManager.h"

#include <array>
#include <cstddef>

namespace la::detail
{
	static constexpr std::size_t cacheLineBytes = 64;

	// Inline 64-byte aligned stack storage for static-extent host containers (zero heap allocations).
	template<typename T, std::size_t CapacityT>
	struct alignas(cacheLineBytes) StaticStorage
	{
		static constexpr bool IsStatic = true;
		static constexpr std::size_t Capacity = CapacityT;

		std::array<T, CapacityT> data {};

		[[nodiscard]] constexpr const T* Data() const noexcept { return data.data(); }
		[[nodiscard]] constexpr T* Data() noexcept { return data.data(); }
	};

	template<typename T>
	struct StaticStorage<T, 0>
	{
		static constexpr bool IsStatic = true;
		static constexpr std::size_t Capacity = 0;

		[[nodiscard]] constexpr const T* Data() const noexcept { return nullptr; }
		[[nodiscard]] constexpr T* Data() noexcept { return nullptr; }
	};

	// Dynamic heap or device storage for dynamic-extent or device containers.
	template<typename T, MemoryDomain DomainT>
	struct DynamicStorage
	{
		static constexpr bool IsStatic = false;

		T* ptr = nullptr;

		[[nodiscard]] constexpr const T* Data() const noexcept { return ptr; }
		[[nodiscard]] constexpr T* Data() noexcept { return ptr; }

		void Allocate(const std::size_t count) noexcept
		{
			LA_ASSUME(count > 0);

			ptr = nullptr;
			if constexpr (OnHost<DomainT>())
				routines::host::Alloc(ptr, count);
			else
				routines::cuda::Alloc(ptr, count);
		}

		void Deallocate() noexcept
		{
			if (ptr != nullptr)
			{
				if constexpr (OnHost<DomainT>())
					routines::host::Free(ptr);
				else
					routines::cuda::Free(ptr);
			}
		}
	};
}	 // namespace la::detail
