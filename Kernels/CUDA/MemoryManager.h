
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Utilities.h"

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	[[nodiscard]] bool Alloc(MemoryBuffer<DomainT>&) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool Free(MemoryBuffer<DomainT>&) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool AllocHost(MemoryBuffer<DomainT>&) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool FreeHost(MemoryBuffer<DomainT>&) noexcept;

	#ifdef __CUDACC__
	REGISTER_TEMPLATE(extern, Alloc, MemoryBuffer,);
	REGISTER_TEMPLATE(extern, Free, MemoryBuffer,);
	REGISTER_TEMPLATE(extern, AllocHost, MemoryBuffer,);
	REGISTER_TEMPLATE(extern, FreeHost, MemoryBuffer,);
	#endif

}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Alloc(MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Free(MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

}	 // namespace la::routines::cuda

#endif
