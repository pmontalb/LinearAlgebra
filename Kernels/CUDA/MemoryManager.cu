

#include "DeviceManager.cuh"
#include "DeviceTraits.cuh"
#include "MemoryManager.h"

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	[[nodiscard]] bool Alloc(MemoryBuffer<DomainT>& buffer) noexcept
	{
		cudaMalloc(buffer.GetRefPointer(), buffer.TotalSize());
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Free(MemoryBuffer<DomainT>& buffer) noexcept
	{
		cudaFree(buffer.GetPointer());
		return device::cuda::CheckForErrors();
	}

	// explicit template instantiations
	REGISTER_TEMPLATE(, Alloc, MemoryBuffer,);
	REGISTER_TEMPLATE(, Free, MemoryBuffer,);
}	 // namespace la::routines::cuda
