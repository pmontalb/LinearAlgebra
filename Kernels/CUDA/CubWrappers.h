
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Utilities.h"

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	[[nodiscard]] bool Sum(typename DomainTraits<DomainT>::Type& sum, const MemoryBuffer<DomainT>& buffer) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool Min(typename DomainTraits<DomainT>::Type& min, const MemoryBuffer<DomainT>& buffer) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool Max(typename DomainTraits<DomainT>::Type& min, const MemoryBuffer<DomainT>& buffer) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool MinMax(typename DomainTraits<DomainT>::Type& min, typename DomainTraits<DomainT>::Type& max, const MemoryBuffer<DomainT>& buffer) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool AbsMin(typename DomainTraits<DomainT>::Type& absMin, const MemoryBuffer<DomainT>& buffer) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool AbsMax(typename DomainTraits<DomainT>::Type& absMax, const MemoryBuffer<DomainT>& buffer) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool AbsMinMax(typename DomainTraits<DomainT>::Type& absMin, typename DomainTraits<DomainT>::Type& absMax, const MemoryBuffer<DomainT>& buffer) noexcept;

	REGISTER_TEMPLATE_RETX_1(extern, Sum, const MemoryBuffer, );
	REGISTER_TEMPLATE_RETX_1(extern, Min, const MemoryBuffer, );
	REGISTER_TEMPLATE_RETXX_1(extern, MinMax, const MemoryBuffer, );
	REGISTER_TEMPLATE_RETX_1(extern, AbsMin, const MemoryBuffer, );
	REGISTER_TEMPLATE_RETX_1(extern, AbsMax, const MemoryBuffer, );
	REGISTER_TEMPLATE_RETXX_1(extern, AbsMinMax, const MemoryBuffer, );

}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Sum(typename DomainTraits<DomainT>::Type& sum, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Min(typename DomainTraits<DomainT>::Type& min, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Max(typename DomainTraits<DomainT>::Type& min, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool MinMax(typename DomainTraits<DomainT>::Type& min, typename DomainTraits<DomainT>::Type& max, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool AbsMin(typename DomainTraits<DomainT>::Type& absMin, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool AbsMax(typename DomainTraits<DomainT>::Type& absMax, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool AbsMinMax(typename DomainTraits<DomainT>::Type& absMin, typename DomainTraits<DomainT>::Type& absMax, const buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
