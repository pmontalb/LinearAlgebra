

#include "DeviceManager.cuh"
#include "DeviceTraits.cuh"
#include "MemoryManager.h"

#include "Impl/LeakChecker.h"

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	[[nodiscard]] bool Alloc(MemoryBuffer<DomainT>& buffer) noexcept
	{
		cudaMalloc(buffer.GetRefPointer(), buffer.TotalSize());

#ifdef CHECK_LEAKS
		debug::LeakChecker::Instance().Register(buffer.pointer);
#endif

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Free(MemoryBuffer<DomainT>& buffer) noexcept
	{
		cudaFree(buffer.GetPointer());

#ifdef CHECK_LEAKS
		debug::LeakChecker::Instance().Deregister(buffer.pointer);
#endif

		return device::cuda::CheckForErrors();
	}

	// explicit template instantiations
	REGISTER_TEMPLATE(, Alloc, MemoryBuffer,);
	REGISTER_TEMPLATE(, Free, MemoryBuffer,);
}	 // namespace la::routines::cuda
