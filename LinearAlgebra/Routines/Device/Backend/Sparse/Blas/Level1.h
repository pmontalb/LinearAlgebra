#pragma once

#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseAddEqual(RealT* const __restrict z, const std::size_t sizeZ, const RealT* const __restrict xValues, const int* const __restrict xIndices,
									  const std::size_t nnz, const RealT alpha) noexcept;

	extern template bool SparseAddEqual(float* const __restrict, const std::size_t, const float* const __restrict, const int* const __restrict, const std::size_t,
										const float) noexcept;
	extern template bool SparseAddEqual(double* const __restrict, const std::size_t, const double* const __restrict, const int* const __restrict, const std::size_t,
										const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool SparseAddEqual(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const int* const __restrict, const std::size_t,
											 const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
}	 // namespace la::routines::cuda

#endif

#ifndef __CUDACC__

#include "Enums/Provider.h"
#include "Utilities/Concepts.h"

#include <cstdlib>
#include <type_traits>

namespace la::device::cblas
{
	LA_ALWAYS_INLINE void SparseAxpy(IsVector auto&& z, const SparseVectorExpression auto& x, const typename std::remove_cvref_t<decltype(z)>::ScalarType alpha = 1) noexcept
	{
		using ZType = std::remove_cvref_t<decltype(z)>;
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(ZType::ProviderValue == XType::ProviderValue);
		static_assert(!IsHostObject<ZType> && !IsHostObject<XType>);
		LA_ASSUME(z.Size() == x.Size());
		if (x.NonZeroes() == 0)
			return;
		if constexpr (ZType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::SparseAddEqual(z.Data(), z.Size(), x.Values().Data(), x.Indices().Data(), x.NonZeroes(), alpha))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<ZType::ProviderValue>();
	}
}	 // namespace la::device::cblas

#endif
