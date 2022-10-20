
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"
#include "Utilities.h"

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	using MemoryTile = buffer::MemoryTile<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	[[nodiscard]] bool Copy(MemoryBuffer<DomainT>& dest, const MemoryBuffer<DomainT>& source);

	template<MathDomain DomainT>
	[[nodiscard]] bool Zero(MemoryBuffer<DomainT>&) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool Fill(MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool Reciprocal(MemoryBuffer<DomainT>&) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool LinSpace(MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool Eye(MemoryTile<DomainT>&) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool OneUpperTriangular(MemoryTile<DomainT>&) noexcept;

	#ifdef __CUDACC__
	REGISTER_TEMPLATE_2(extern, Copy, MemoryBuffer, const MemoryBuffer,);
	REGISTER_TEMPLATE(extern, Zero, MemoryBuffer,);
	REGISTER_TEMPLATE_1_1(extern, Fill, MemoryBuffer,);
	REGISTER_TEMPLATE(extern, Reciprocal, MemoryBuffer,);
	REGISTER_TEMPLATE_1_2(extern, LinSpace, MemoryBuffer,);
	REGISTER_TEMPLATE(extern, Eye, MemoryTile,);
	REGISTER_TEMPLATE(extern, OneUpperTriangular, MemoryTile,);
	#endif

}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	using MemoryTile = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	[[nodiscard]] bool Copy(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&)
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Zero(MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Fill(MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Reciprocal(MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool LinSpace(MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Eye(MemoryTile<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool OneUpperTriangular(MemoryTile<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
