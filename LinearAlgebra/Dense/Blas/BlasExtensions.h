#pragma once

#include "../Enums/VectorOperation.h"
#include "Dense/Vector/Extent.h"
#include "Routines/Device/Extensions.h"
#include "Routines/Device/Initializers.h"
#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"

#include <cassert>

namespace la
{
	struct IsContiguousTag
	{
	};

	template<VectorOperation OpV = VectorOperation::Set>
	constexpr void HadamardProduct(IsVector auto&& z, const IsVector auto& x, const IsVector auto& y) noexcept
	{
		using ZType = std::remove_cvref_t<decltype(z)>;
		static_assert(ZType::IsMutable);
		static_assert(IsHostObject<ZType>, "HadamardProduct free function currently supports host vectors");
		const std::size_t n = CommonSize(z, x, y);
		host::kernel::HadamardProduct<OpV>(z.Data(), x.Data(), y.Data(), n, z.Stride(), x.Stride(), y.Stride());
	}

	inline void Zero(IsVector auto&& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(XType::IsMutable);
		const std::size_t n = CommonSize(x);
		if (n == 0)
			return;
		if constexpr (IsHostObject<XType>)
			host::kernel::Zero(x.Data(), n, x.Stride());
		else
		{
			LA_ASSUME(x.Stride() == 1);
			routines::device::Zero<XType::ProviderValue>(x.Data(), n);
		}
	}

	inline void Zero(IsMatrix auto&& A, IsContiguousTag) noexcept
	{
		using MatT = std::remove_cvref_t<decltype(A)>;
		static_assert(MatT::IsMutable);
		LA_ASSUME(A.IsContiguous());
		const std::size_t n = A.Size();
		if (n == 0)
			return;
		if constexpr (IsHostObject<MatT>)
			host::kernel::Zero(A.Data(), n, 1);
		else
			routines::device::Zero<MatT::ProviderValue>(A.Data(), n);
	}

	inline void Zero(IsMatrix auto&& A) noexcept
	{
		using MatT = std::remove_cvref_t<decltype(A)>;
		static_assert(MatT::IsMutable);
		if (A.IsContiguous())
		{
			Zero(A, IsContiguousTag {});
			return;
		}
		if constexpr (IsColumnWiseMatrix<MatT>)
		{
			for (std::size_t j = 0; j < A.Cols(); ++j)
				Zero(A.Column(j));
		}
		else
		{
			for (std::size_t i = 0; i < A.Rows(); ++i)
				Zero(A.Row(i));
		}
	}

	[[nodiscard]] inline auto Sum(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using ScalarT = typename XType::ScalarType;
		const std::size_t n = CommonSize(x);
		if (n == 0)
			return ScalarT { 0 };
		if constexpr (IsHostObject<XType>)
			return host::kernel::Sum(x.Data(), n, x.Stride());
		else
		{
			LA_ASSUME(x.Stride() == 1);
			return routines::device::Sum<XType::ProviderValue>(x.Data(), n);
		}
	}
}	 // namespace la
