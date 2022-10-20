
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"

#include "Kernels/CUDA/Initializer.h"

#include "Impl/Assert.h"

namespace la::routines::device
{
	template<Provider ProviderT, MathDomain DomainT>
	inline void Copy(buffer::MemoryBuffer<ProviderT, DomainT>& dest, const buffer::MemoryBuffer<ProviderT, DomainT>& source)
	{
		static_assert(OnDevice<ProviderT>());

		assert(dest.pointer != 0);
		assert(source.pointer != 0);

		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Copy(dest, source))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void Zero(buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Zero(buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void Fill(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const typename DomainTraits<DomainT>::Type value) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Fill(buffer, value))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void Reciprocal(buffer::MemoryBuffer<ProviderT, DomainT>& buffer) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Reciprocal(buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void LinSpace(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const typename DomainTraits<DomainT>::Type x0, const typename DomainTraits<DomainT>::Type x1) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		assert(buffer.pointer != 0);
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::LinSpace(buffer, x0, x1))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void Eye(buffer::MemoryTile<ProviderT, DomainT>& buffer) noexcept
	{
		assert(buffer.pointer != 0);
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::Eye(buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void OneUpperTriangular(buffer::MemoryTile<ProviderT, DomainT>& buffer) noexcept
	{
		assert(buffer.pointer != 0);
		if constexpr (ProviderT == Provider::cuBlas)
		{
			if (!la::routines::cuda::OneUpperTriangular(buffer))
				std::abort();
		}
		else
			StaticAssertFail<ProviderT>();
	}
}	 // namespace la::routines::host
