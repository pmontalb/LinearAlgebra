#pragma once

#include "Utilities/Assert.h"
#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	[[nodiscard]] bool Alloc(void*& ptr, const std::size_t bytes) noexcept;
	[[nodiscard]] bool Free(void*& ptr) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	[[nodiscard]] inline bool Alloc(void*&, const std::size_t) noexcept
	{
		LA_FAIL();
		return false;
	}

	[[nodiscard]] inline bool Free(void*&) noexcept
	{
		LA_FAIL();
		return false;
	}
}	 // namespace la::routines::cuda

#endif

namespace la::routines::cuda
{
	template<typename T>
	LA_ALWAYS_INLINE void Alloc(T*& ptr, const std::size_t count) noexcept
	{
		LA_ASSUME(ptr == nullptr);
		LA_ASSUME(count > 0);
		void* raw = nullptr;
		LA_CUDA_CHECK(Alloc(raw, count * sizeof(T)));
		ptr = static_cast<T*>(raw);
		LA_ASSUME(ptr != nullptr);
	}

	template<typename T>
	LA_ALWAYS_INLINE void Free(T*& ptr) noexcept
	{
		LA_ASSUME(ptr != nullptr);
		void* raw = ptr;
		LA_CUDA_CHECK(Free(raw));
		ptr = nullptr;
	}
}	 // namespace la::routines::cuda
