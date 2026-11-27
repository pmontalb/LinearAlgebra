#pragma once

#include "Routines/Host/Backend/Sparse/Blas/Level1.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level1.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <cassert>
#include <cstddef>
#include <type_traits>

namespace la::sparse
{
	// z += alpha * x  (dense vector += alpha * sparse vector)
	template<IsVector DenseVecT, SparseVectorExpression SparseVecT>
	inline void Axpy(DenseVecT&& z, const SparseVecT& x, const typename std::remove_cvref_t<DenseVecT>::ScalarType alpha = 1) noexcept
	{
		using ZType = std::remove_cvref_t<DenseVecT>;
		using XType = std::remove_cvref_t<SparseVecT>;
		using RealT = typename ZType::ScalarType;
		static_assert(ZType::IsMutable);
		static_assert(ZType::ProviderValue == XType::ProviderValue);
		static_assert(std::same_as<RealT, typename XType::ScalarType>);
		assert(z.Size() == x.Size());

		if (x.NonZeroes() == 0)
			return;

		if constexpr (IsHostObject<ZType>)
		{
			assert(z.IsContiguous());
#if defined(LA_FORCE_KERNEL_SPARSE_L1)
			host::kernel::SparseAxpy(z.Data(), x.Values().Data(), x.Indices().Data(), x.NonZeroes(), alpha);
#elif defined(LA_FORCE_BACKEND_SPARSE_L1)
			host::cblas::SparseAxpy(z, x, alpha);
#else
			if constexpr (host::detail::overrideLevel1)
				host::kernel::SparseAxpy(z.Data(), x.Values().Data(), x.Indices().Data(), x.NonZeroes(), alpha);
			else
				host::cblas::SparseAxpy(z, x, alpha);
#endif
		}
		else
		{
			la::routines::SparseAddEqual<ZType::ProviderValue>(z.Data(), z.Size(), x.Values().Data(), x.Indices().Data(), x.NonZeroes(), alpha);
		}
	}
}	 // namespace la::sparse
