#pragma once

#include "Routines/Host/Backend/Dense/Blas/Level1.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"

#include "Routines/Device/Backend/Dense/Blas/Level1.h"
#include "Routines/Device/Kernels/Dense/Blas/Level1.h"

#include "Dense/Vector/Extent.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace la
{
	[[nodiscard]] inline auto Dot(const IsVector auto& x, const IsVector auto& y) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(XType::ProviderValue == YType::ProviderValue);

		if constexpr (IsHostObject<XType>)
		{
#if defined(LA_FORCE_KERNEL_L1)
			const auto n = CommonSize(x, y);
			LA_ASSUME(n > 0);
			if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
				return host::kernel::Dot(x.Data(), y.Data(), n);
			else if constexpr ((XType::StaticStride != Dynamic && XType::StaticStride > 1) || (YType::StaticStride != Dynamic && YType::StaticStride > 1))
				return host::kernel::Dot(x.Data(), x.Stride(), y.Data(), y.Stride(), n);
			else if (x.Stride() == 1 && y.Stride() == 1)
				return host::kernel::Dot(x.Data(), y.Data(), n);
			else
				return host::kernel::Dot(x.Data(), x.Stride(), y.Data(), y.Stride(), n);
#elif defined(LA_FORCE_BACKEND_L1)
			return host::cblas::Dot(x, y);
#else
			if constexpr (host::detail::overrideLevel1)
			{
				const auto n = CommonSize(x, y);
				LA_ASSUME(n > 0);
				if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
					return host::kernel::Dot(x.Data(), y.Data(), n);
				else if constexpr ((XType::StaticStride != Dynamic && XType::StaticStride > 1) || (YType::StaticStride != Dynamic && YType::StaticStride > 1))
					return host::kernel::Dot(x.Data(), x.Stride(), y.Data(), y.Stride(), n);
				else if (x.Stride() == 1 && y.Stride() == 1)
					return host::kernel::Dot(x.Data(), y.Data(), n);
				else
					return host::kernel::Dot(x.Data(), x.Stride(), y.Data(), y.Stride(), n);
			}
			else
				return host::cblas::Dot(x, y);
#endif
		}
		else
			return device::cblas::Dot(x, y);
	}

	[[nodiscard]] inline auto EuclideanNormSquared(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;

		if constexpr (IsHostObject<XType>)
		{
			const auto n = CommonSize(x);
			LA_ASSUME(n > 0);
			if constexpr (XType::StaticStride == 1)
				return host::kernel::EuclideanNormSquared(x.Data(), n);
			else if constexpr (XType::StaticStride != Dynamic)
				return host::kernel::EuclideanNormSquared(x.Data(), n, x.Stride());
			else if (x.Stride() == 1)
				return host::kernel::EuclideanNormSquared(x.Data(), n);
			else
				return host::kernel::EuclideanNormSquared(x.Data(), n, x.Stride());
		}
		else
		{
			const auto norm = device::cblas::EuclideanNorm(x);
			return norm * norm;
		}
	}

	[[nodiscard]] inline auto EuclideanNorm(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;

		if constexpr (IsHostObject<XType>)
		{
#if defined(LA_FORCE_KERNEL_L1)
			const auto n = CommonSize(x);
			LA_ASSUME(n > 0);
			if constexpr (XType::StaticStride == 1)
				return host::kernel::EuclideanNorm(x.Data(), n);
			else if constexpr (XType::StaticStride != Dynamic)
				return host::kernel::EuclideanNorm(x.Data(), n, x.Stride());
			else if (x.Stride() == 1)
				return host::kernel::EuclideanNorm(x.Data(), n);
			else
				return host::kernel::EuclideanNorm(x.Data(), n, x.Stride());
#elif defined(LA_FORCE_BACKEND_L1)
			return host::cblas::EuclideanNorm(x);
#else
			if constexpr (host::detail::overrideLevel1)
			{
				const auto n = CommonSize(x);
				LA_ASSUME(n > 0);
				if constexpr (XType::StaticStride == 1)
					return host::kernel::EuclideanNorm(x.Data(), n);
				else if constexpr (XType::StaticStride != Dynamic)
					return host::kernel::EuclideanNorm(x.Data(), n, x.Stride());
				else if (x.Stride() == 1)
					return host::kernel::EuclideanNorm(x.Data(), n);
				else
					return host::kernel::EuclideanNorm(x.Data(), n, x.Stride());
			}
			else
				return host::cblas::EuclideanNorm(x);
#endif
		}
		else
			return device::cblas::EuclideanNorm(x);
	}

	[[nodiscard]] inline auto AbsoluteSum(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;

		if constexpr (IsHostObject<XType>)
		{
#if defined(LA_FORCE_KERNEL_L1)
			const auto n = CommonSize(x);
			LA_ASSUME(n > 0);
			if constexpr (XType::StaticStride == 1)
				return host::kernel::AbsoluteSum(x.Data(), n);
			else if constexpr (XType::StaticStride != Dynamic)
				return host::kernel::AbsoluteSum(x.Data(), n, x.Stride());
			else if (x.Stride() == 1)
				return host::kernel::AbsoluteSum(x.Data(), n);
			else
				return host::kernel::AbsoluteSum(x.Data(), n, x.Stride());
#elif defined(LA_FORCE_BACKEND_L1)
			return host::cblas::AbsoluteSum(x);
#else
			if constexpr (host::detail::overrideLevel1)
			{
				const auto n = CommonSize(x);
				LA_ASSUME(n > 0);
				if constexpr (XType::StaticStride == 1)
					return host::kernel::AbsoluteSum(x.Data(), n);
				else if constexpr (XType::StaticStride != Dynamic)
					return host::kernel::AbsoluteSum(x.Data(), n, x.Stride());
				else if (x.Stride() == 1)
					return host::kernel::AbsoluteSum(x.Data(), n);
				else
					return host::kernel::AbsoluteSum(x.Data(), n, x.Stride());
			}
			else
				return host::cblas::AbsoluteSum(x);
#endif
		}
		else
			return device::cblas::AbsoluteSum(x);
	}

	inline void Copy(IsVector auto&& x, const IsVector auto& y) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(XType::ProviderValue == YType::ProviderValue);

		const auto n = CommonSize(x, y);
		LA_ASSUME(n > 0);
		if constexpr (IsHostObject<XType>)
		{
			if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
				host::kernel::Copy(x.Data(), y.Data(), n);
			else if constexpr ((XType::StaticStride != Dynamic && XType::StaticStride > 1) || (YType::StaticStride != Dynamic && YType::StaticStride > 1))
				host::kernel::Copy(x.Data(), y.Data(), n, x.Stride(), y.Stride());
			else if (x.Stride() == 1 && y.Stride() == 1)
				host::kernel::Copy(x.Data(), y.Data(), n);
			else
				host::kernel::Copy(x.Data(), y.Data(), n, x.Stride(), y.Stride());
		}
		else
		{
			LA_ASSUME(x.IsContiguous());
			LA_ASSUME(y.IsContiguous());
			device::kernel::Copy(x.Data(), y.Data(), n);
		}
	}

	inline void ScaledMultiplyAdd(IsVector auto&& x, const IsVector auto& y, const typename std::remove_cvref_t<decltype(x)>::ScalarType alpha,
								  const typename std::remove_cvref_t<decltype(x)>::ScalarType beta = 0) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(XType::ProviderValue == YType::ProviderValue);

		const auto n = CommonSize(x, y);
		LA_ASSUME(n > 0);
		if constexpr (IsHostObject<XType>)
		{
			if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
				host::kernel::ScaledMultiplyAdd(x.Data(), y.Data(), alpha, beta, n);
			else if constexpr ((XType::StaticStride != Dynamic && XType::StaticStride > 1) || (YType::StaticStride != Dynamic && YType::StaticStride > 1))
				host::kernel::ScaledMultiplyAdd(x.Data(), y.Data(), alpha, beta, n, x.Stride(), y.Stride());
			else if (x.Stride() == 1 && y.Stride() == 1)
				host::kernel::ScaledMultiplyAdd(x.Data(), y.Data(), alpha, beta, n);
			else
				host::kernel::ScaledMultiplyAdd(x.Data(), y.Data(), alpha, beta, n, x.Stride(), y.Stride());
		}
		else
		{
			if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
				device::kernel::ScaledMultiplyAdd(x.Data(), y.Data(), alpha, beta, n);
			else
				device::kernel::ScaledMultiplyAdd(x.Data(), y.Data(), alpha, beta, n, x.Stride(), y.Stride());
		}
	}

	inline void ScaledMultiplyAddEqual(IsVector auto&& x, const IsVector auto& y, const typename std::remove_cvref_t<decltype(x)>::ScalarType alpha) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(XType::ProviderValue == YType::ProviderValue);

		if constexpr (IsHostObject<XType>)
		{
#if defined(LA_FORCE_KERNEL_L1)
			const auto n = CommonSize(x, y);
			LA_ASSUME(n > 0);
			if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
				host::kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, n);
			else if constexpr ((XType::StaticStride != Dynamic && XType::StaticStride > 1) || (YType::StaticStride != Dynamic && YType::StaticStride > 1))
				host::kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, n, x.Stride(), y.Stride());
			else if (x.Stride() == 1 && y.Stride() == 1)
				host::kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, n);
			else
				host::kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, n, x.Stride(), y.Stride());
#elif defined(LA_FORCE_BACKEND_L1)
			host::cblas::ScaledMultiplyAddEqual(x, y, alpha);
#else
			if constexpr (host::detail::overrideLevel1)
			{
				const auto n = CommonSize(x, y);
				LA_ASSUME(n > 0);
				if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
					host::kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, n);
				else if constexpr ((XType::StaticStride != Dynamic && XType::StaticStride > 1) || (YType::StaticStride != Dynamic && YType::StaticStride > 1))
					host::kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, n, x.Stride(), y.Stride());
				else if (x.Stride() == 1 && y.Stride() == 1)
					host::kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, n);
				else
					host::kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, n, x.Stride(), y.Stride());
			}
			else
				host::cblas::ScaledMultiplyAddEqual(x, y, alpha);
#endif
		}
		else
		{
#if defined(LA_FORCE_KERNEL_L1)
			const auto n = CommonSize(x, y);
			LA_ASSUME(n > 0);
			if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
				device::kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, n);
			else
				device::kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, n, x.Stride(), y.Stride());
#else
			device::cblas::ScaledMultiplyAddEqual(x, y, alpha);
#endif
		}
	}

	inline void Scale(IsVector auto&& x, const typename std::remove_cvref_t<decltype(x)>::ScalarType alpha) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;

		if constexpr (IsHostObject<XType>)
		{
#if defined(LA_FORCE_KERNEL_L1)
			const auto n = CommonSize(x);
			LA_ASSUME(n > 0);
			if constexpr (XType::StaticStride == 1)
				host::kernel::Scale(x.Data(), alpha, n);
			else if constexpr (XType::StaticStride != Dynamic)
				host::kernel::Scale(x.Data(), alpha, n, x.Stride());
			else if (x.Stride() == 1)
				host::kernel::Scale(x.Data(), alpha, n);
			else
				host::kernel::Scale(x.Data(), alpha, n, x.Stride());
#elif defined(LA_FORCE_BACKEND_L1)
			host::cblas::Scale(x, alpha);
#else
			if constexpr (host::detail::overrideLevel1)
			{
				const auto n = CommonSize(x);
				LA_ASSUME(n > 0);
				if constexpr (XType::StaticStride == 1)
					host::kernel::Scale(x.Data(), alpha, n);
				else if constexpr (XType::StaticStride != Dynamic)
					host::kernel::Scale(x.Data(), alpha, n, x.Stride());
				else if (x.Stride() == 1)
					host::kernel::Scale(x.Data(), alpha, n);
				else
					host::kernel::Scale(x.Data(), alpha, n, x.Stride());
			}
			else
				host::cblas::Scale(x, alpha);
#endif
		}
		else
		{
#if defined(LA_FORCE_KERNEL_L1)
			const auto n = CommonSize(x);
			LA_ASSUME(n > 0);
			if constexpr (XType::StaticStride == 1)
				device::kernel::Scale(x.Data(), alpha, n);
			else
				device::kernel::Scale(x.Data(), alpha, n, x.Stride());
#else
			device::cblas::Scale(x, alpha);
#endif
		}
	}

	template<std::floating_point RealT>
	inline void GivensRotation(const RealT a, const RealT b, RealT& cosTheta, RealT& sinTheta) noexcept
	{
		host::kernel::GivensRotation(a, b, cosTheta, sinTheta);
	}

	template<std::floating_point RealT>
	constexpr void ApplyGivensRotation(RealT& x, RealT& y, const RealT cosTheta, const RealT sinTheta) noexcept
	{
		host::kernel::ApplyGivensRotation(x, y, cosTheta, sinTheta);
	}
}	 // namespace la
