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
