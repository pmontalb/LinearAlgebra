#pragma once

#include "Routines/Host/Backend/Sparse/Blas/Level1.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level1.h"

#include "Routines/Device/Backend/Sparse/Blas/Level1.h"

#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace la::sparse
{
	// z += alpha * x  (dense vector += alpha * sparse vector)
	inline void Axpy(IsVector auto&& z, const SparseVectorExpression auto& x, const typename std::remove_cvref_t<decltype(z)>::ScalarType alpha = 1) noexcept
	{
		using ZType = std::remove_cvref_t<decltype(z)>;
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(ZType::ProviderValue == XType::ProviderValue);
		static_assert(std::same_as<typename ZType::ScalarType, typename XType::ScalarType>);
		LA_ASSUME(z.Size() == x.Size());

		if (x.NonZeroes() == 0)
			return;

		if constexpr (IsHostObject<ZType>)
		{
			LA_ASSUME(z.IsContiguous());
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
			device::cblas::SparseAxpy(z, x, alpha);
	}
}	 // namespace la::sparse
