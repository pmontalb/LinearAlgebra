#include "DeviceManager.cuh"
#include "MemoryManager.h"

#include "Utilities/LeakChecker.h"

#include <cstdint>

namespace la::routines::cuda
{
	[[nodiscard]] bool Alloc(void*& ptr, const std::size_t bytes) noexcept
	{
		cudaMalloc(&ptr, bytes);

#ifdef CHECK_LEAKS
		// NOLINTNEXTLINE
		debug::LeakChecker::Instance().Register(reinterpret_cast<std::uintptr_t>(ptr));
#endif

		return device::cuda::CheckForErrors();
	}

	[[nodiscard]] bool Free(void*& ptr) noexcept
	{
#ifdef CHECK_LEAKS
		// NOLINTNEXTLINE
		debug::LeakChecker::Instance().Deregister(reinterpret_cast<std::uintptr_t>(ptr));
#endif

		cudaFree(ptr);
		ptr = nullptr;

		return device::cuda::CheckForErrors();
	}
}	 // namespace la::routines::cuda
