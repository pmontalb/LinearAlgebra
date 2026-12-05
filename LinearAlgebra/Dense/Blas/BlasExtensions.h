#pragma once

#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"

#include "Routines/Device/Backend/Dense/Blas/BlasExtensions.h"
#include "Routines/Device/Kernels/Dense/Blas/BlasExtensions.h"

#include "Dense/Enums/VectorOperation.h"
#include "Dense/Vector/Extent.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"

#include <cstddef>
#include <type_traits>

namespace la
{
	struct IsContiguousTag
	{
	};

	template<VectorOperation OpV = VectorOperation::Set>
	constexpr void HadamardProduct(IsVector auto&& z, const IsVector auto& x, const IsVector auto& y) noexcept
	{
		using ZType = std::remove_cvref_t<decltype(z)>;
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(ZType::ProviderValue == XType::ProviderValue);
		static_assert(ZType::ProviderValue == YType::ProviderValue);

		const auto n = CommonSize(z, x, y);
		LA_ASSUME(n > 0);
		if constexpr (IsHostObject<ZType>)
		{
			if constexpr (ZType::StaticStride == 1 && XType::StaticStride == 1 && YType::StaticStride == 1)
				host::kernel::HadamardProduct<OpV>(z.Data(), x.Data(), y.Data(), n);
			else if constexpr ((ZType::StaticStride != Dynamic && ZType::StaticStride > 1) || (XType::StaticStride != Dynamic && XType::StaticStride > 1) ||
							   (YType::StaticStride != Dynamic && YType::StaticStride > 1))
				host::kernel::HadamardProduct<OpV>(z.Data(), x.Data(), y.Data(), n, z.Stride(), x.Stride(), y.Stride());
			else if (z.Stride() == 1 && x.Stride() == 1 && y.Stride() == 1)
				host::kernel::HadamardProduct<OpV>(z.Data(), x.Data(), y.Data(), n);
			else
				host::kernel::HadamardProduct<OpV>(z.Data(), x.Data(), y.Data(), n, z.Stride(), x.Stride(), y.Stride());
		}
		else
		{
			if constexpr (ZType::StaticStride == 1 && XType::StaticStride == 1 && YType::StaticStride == 1)
				device::kernel::HadamardProduct<OpV>(z.Data(), x.Data(), y.Data(), n);
			else
				device::kernel::HadamardProduct<OpV>(z.Data(), x.Data(), y.Data(), n, z.Stride(), x.Stride(), y.Stride());
		}
	}

	inline void Zero(IsVector auto&& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;

		const auto n = CommonSize(x);
		LA_ASSUME(n > 0);
		if constexpr (IsHostObject<XType>)
		{
			if constexpr (XType::StaticStride == 1)
				host::kernel::Zero(x.Data(), n);
			else if constexpr (XType::StaticStride != Dynamic)
				host::kernel::Zero(x.Data(), n, x.Stride());
			else if (x.Stride() == 1)
				host::kernel::Zero(x.Data(), n);
			else
				host::kernel::Zero(x.Data(), n, x.Stride());
		}
		else
			device::kernel::Zero(x.Data(), n);
	}

	inline void Zero(IsMatrix auto&& A, IsContiguousTag) noexcept
	{
		using MatT = std::remove_cvref_t<decltype(A)>;
		LA_ASSUME(A.IsContiguous());

		const auto n = A.Size();
		LA_ASSUME(n > 0);
		if constexpr (IsHostObject<MatT>)
			host::kernel::Zero(A.Data(), n);
		else
			device::kernel::Zero(A.Data(), n);
	}

	inline void Zero(IsMatrix auto&& A) noexcept
	{
		using MatT = std::remove_cvref_t<decltype(A)>;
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

		const auto n = CommonSize(x);
		LA_ASSUME(n > 0);
		if constexpr (IsHostObject<XType>)
		{
			if constexpr (XType::StaticStride == 1)
				return host::kernel::Sum(x.Data(), n);
			else if constexpr (XType::StaticStride != Dynamic)
				return host::kernel::Sum(x.Data(), n, x.Stride());
			else if (x.Stride() == 1)
				return host::kernel::Sum(x.Data(), n);
			else
				return host::kernel::Sum(x.Data(), n, x.Stride());
		}
		else
		{
			if constexpr (XType::StaticStride == 1)
				return device::kernel::Sum(x.Data(), n);
			else if constexpr (XType::StaticStride != Dynamic)
				return device::kernel::Sum(x.Data(), n, x.Stride());
			else if (x.Stride() == 1)
				return device::kernel::Sum(x.Data(), n);
			else
				return device::kernel::Sum(x.Data(), n, x.Stride());
		}
	}
}	 // namespace la
