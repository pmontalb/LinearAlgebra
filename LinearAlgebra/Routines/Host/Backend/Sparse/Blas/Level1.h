#pragma once

#include "Routines/Host/Kernels/Sparse/Blas/Level1.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <cassert>
#include <cstddef>
#include <type_traits>

namespace la::host::cblas
{
	// z += alpha * x  (dense vector += alpha * sparse vector)
	template<IsVector DenseVecT, SparseVectorExpression SparseVecT>
	LA_ALWAYS_INLINE void SparseAxpy(DenseVecT&& z, const SparseVecT& x, const typename std::remove_cvref_t<DenseVecT>::ScalarType alpha = 1) noexcept
	{
		using ZType = std::remove_cvref_t<DenseVecT>;
		using XType = std::remove_cvref_t<SparseVecT>;
		static_assert(ZType::IsMutable);
		static_assert(IsHostObject<ZType> && IsHostObject<XType>);
		LA_ASSUME(z.Size() == x.Size());
		LA_ASSUME(z.IsContiguous());

		if (x.NonZeroes() == 0)
			return;

#if defined(LA_USE_MKL)
		using RealT = typename ZType::ScalarType;
		if constexpr (std::is_same_v<RealT, double>)
			cblas_daxpyi(static_cast<int>(x.NonZeroes()), alpha, x.Values().Data(), x.Indices().Data(), z.Data());
		else if constexpr (std::is_same_v<RealT, float>)
			cblas_saxpyi(static_cast<int>(x.NonZeroes()), alpha, x.Values().Data(), x.Indices().Data(), z.Data());
		else
			kernel::SparseAxpy(z.Data(), x.Values().Data(), x.Indices().Data(), x.NonZeroes(), alpha);
#else
		kernel::SparseAxpy(z.Data(), x.Values().Data(), x.Indices().Data(), x.NonZeroes(), alpha);
#endif
	}
}	 // namespace la::host::cblas
