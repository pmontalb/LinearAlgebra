
#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Routines/Device/Dense/Blas/Level1.h"
#include "Utilities/Compare.h"

#ifdef LA_USE_EIGEN
	#include "Routines/Host/Kernels/EigenMap.h"
#endif

#include <cassert>
#include <cstddef>
#include <type_traits>

namespace la::host::cblas
{
	[[nodiscard]] LA_ALWAYS_INLINE auto Dot(const IsVector auto& x, const IsVector auto& y) noexcept
	{
		static_assert(IsHostObject<decltype(x)> && IsHostObject<decltype(y)>);
		assert(x.Size() == y.Size());
#ifdef LA_USE_EIGEN
		return detail::EigenMap(x).dot(detail::EigenMap(y));
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using RealT = typename std::decay_t<decltype(x)>::ScalarType;
		const int n = static_cast<int>(x.Size());
		const int incX = static_cast<int>(x.Stride());
		const int incY = static_cast<int>(y.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			return cblas_ddot(n, x.Data(), incX, y.Data(), incY);
		else if constexpr (std::is_same_v<RealT, float>)
			return cblas_sdot(n, x.Data(), incX, y.Data(), incY);
		else
			return kernel::Dot(x.Data(), x.Stride(), y.Data(), y.Stride(), x.Size());
#else
		return kernel::Dot(x.Data(), x.Stride(), y.Data(), y.Stride(), x.Size());
#endif
	}

	[[nodiscard]] LA_ALWAYS_INLINE auto EuclideanNorm(const IsVector auto& x) noexcept
	{
		static_assert(IsHostObject<decltype(x)>);
#ifdef LA_USE_EIGEN
		return detail::EigenMap(x).norm();
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using RealT = typename std::decay_t<decltype(x)>::ScalarType;
		const int n = static_cast<int>(x.Size());
		const int incX = static_cast<int>(x.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			return cblas_dnrm2(n, x.Data(), incX);
		else if constexpr (std::is_same_v<RealT, float>)
			return cblas_snrm2(n, x.Data(), incX);
		else
			return kernel::EuclideanNorm(x.Data(), x.Size(), x.Stride());
#else
		return kernel::EuclideanNorm(x.Data(), x.Size(), x.Stride());
#endif
	}

	[[nodiscard]] LA_ALWAYS_INLINE auto AbsoluteSum(const IsVector auto& x) noexcept
	{
		static_assert(IsHostObject<decltype(x)>);
#ifdef LA_USE_EIGEN
		return detail::EigenMap(x).cwiseAbs().sum();
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using RealT = typename std::decay_t<decltype(x)>::ScalarType;
		const int n = static_cast<int>(x.Size());
		const int incX = static_cast<int>(x.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			return cblas_dasum(n, x.Data(), incX);
		else if constexpr (std::is_same_v<RealT, float>)
			return cblas_sasum(n, x.Data(), incX);
		else
			return kernel::AbsoluteSum(x.Data(), x.Size(), x.Stride());
#else
		return kernel::AbsoluteSum(x.Data(), x.Size(), x.Stride());
#endif
	}

	LA_ALWAYS_INLINE void ScaledMultiplyAddEqual(IsVector auto&& x, const IsVector auto& y, const typename std::decay_t<decltype(x)>::ScalarType alpha) noexcept
	{
		static_assert(IsHostObject<decltype(x)> && IsHostObject<decltype(y)>);
		assert(x.Size() == y.Size());
#ifdef LA_USE_EIGEN
		detail::EigenMap(x).noalias() += alpha * detail::EigenMap(y);
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using RealT = typename std::decay_t<decltype(x)>::ScalarType;
		const int n = static_cast<int>(x.Size());
		const int incX = static_cast<int>(x.Stride());
		const int incY = static_cast<int>(y.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			cblas_daxpy(n, alpha, y.Data(), incY, x.Data(), incX);
		else if constexpr (std::is_same_v<RealT, float>)
			cblas_saxpy(n, alpha, y.Data(), incY, x.Data(), incX);
		else
			kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, x.Size(), x.Stride(), y.Stride());
#else
		kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, x.Size(), x.Stride(), y.Stride());
#endif
	}

	LA_ALWAYS_INLINE void Scale(IsVector auto&& x, const typename std::decay_t<decltype(x)>::ScalarType alpha) noexcept
	{
		static_assert(IsHostObject<decltype(x)>);
#ifdef LA_USE_EIGEN
		detail::EigenMap(x) *= alpha;
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using RealT = typename std::decay_t<decltype(x)>::ScalarType;
		const int n = static_cast<int>(x.Size());
		const int incX = static_cast<int>(x.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			cblas_dscal(n, alpha, x.Data(), incX);
		else if constexpr (std::is_same_v<RealT, float>)
			cblas_sscal(n, alpha, x.Data(), incX);
		else
			kernel::Scale(x.Data(), alpha, x.Size(), x.Stride());
#else
		kernel::Scale(x.Data(), alpha, x.Size(), x.Stride());
#endif
	}
}	 // namespace la::host::cblas

namespace la::device::kernel
{
	LA_ALWAYS_INLINE void Copy(IsVector auto&& x, const IsVector auto& y) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(XType::IsMutable);
		static_assert(!IsHostObject<XType> && !IsHostObject<YType>);
		static_assert(XType::ProviderValue == YType::ProviderValue);
		assert(x.Size() == y.Size());
		x.CopyFrom(y);
	}

	LA_ALWAYS_INLINE void ScaledMultiplyAddEqual(IsVector auto&& x, const IsVector auto& y, const typename std::remove_cvref_t<decltype(x)>::ScalarType alpha) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(XType::IsMutable);
		static_assert(!IsHostObject<XType> && !IsHostObject<YType>);
		static_assert(XType::ProviderValue == YType::ProviderValue);
		assert(x.Size() == y.Size());
		if (x.Empty())
			return;
		if constexpr (XType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::kernel::AddEqual(x.Data(), y.Data(), x.Size(), x.Stride(), y.Stride(), alpha))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<XType::ProviderValue>();
	}

	LA_ALWAYS_INLINE void Scale(IsVector auto&& x, const typename std::remove_cvref_t<decltype(x)>::ScalarType alpha) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(XType::IsMutable);
		static_assert(!IsHostObject<XType>);
		if (x.Empty())
			return;
		if constexpr (XType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::kernel::Scale(x.Data(), x.Size(), x.Stride(), alpha))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<XType::ProviderValue>();
	}

	LA_ALWAYS_INLINE void ScaledMultiplyAdd(IsVector auto&& x, const IsVector auto& y, const typename std::remove_cvref_t<decltype(x)>::ScalarType alpha,
								  const typename std::remove_cvref_t<decltype(x)>::ScalarType beta = 0) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(XType::IsMutable);
		static_assert(!IsHostObject<XType> && !IsHostObject<YType>);
		static_assert(XType::ProviderValue == YType::ProviderValue);
		assert(x.Size() == y.Size());
		if (x.Empty())
			return;
		if (la::IsEqual(beta, typename XType::ScalarType { 0 }))
		{
			x.CopyFrom(y);
			la::device::kernel::Scale(x, alpha);
		}
		else
		{
			la::device::kernel::Scale(x, beta);
			la::device::kernel::ScaledMultiplyAddEqual(x, y, alpha);
		}
	}
}	 // namespace la::device::kernel

namespace la::device::cblas
{
	[[nodiscard]] LA_ALWAYS_INLINE auto Dot(const IsVector auto& x, const IsVector auto& y) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		using RealT = typename XType::ScalarType;
		static_assert(!IsHostObject<XType> && !IsHostObject<YType>);
		static_assert(XType::ProviderValue == YType::ProviderValue);
		assert(x.Size() == y.Size());
		if (x.Empty())
			return RealT { 0 };
		return la::routines::device::Dot<XType::ProviderValue>(x.Data(), y.Data(), x.Size(), x.Stride(), y.Stride());
	}

	[[nodiscard]] LA_ALWAYS_INLINE auto EuclideanNorm(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using RealT = typename XType::ScalarType;
		static_assert(!IsHostObject<XType>);
		if (x.Empty())
			return RealT { 0 };
		return la::routines::device::EuclideanNorm<XType::ProviderValue>(x.Data(), x.Size(), x.Stride());
	}

	[[nodiscard]] LA_ALWAYS_INLINE auto AbsoluteSum(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using RealT = typename XType::ScalarType;
		static_assert(!IsHostObject<XType>);
		if (x.Empty())
			return RealT { 0 };
		return la::routines::device::AbsoluteSum<XType::ProviderValue>(x.Data(), x.Size(), x.Stride());
	}

	LA_ALWAYS_INLINE void ScaledMultiplyAddEqual(IsVector auto&& x, const IsVector auto& y, const typename std::remove_cvref_t<decltype(x)>::ScalarType alpha) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(XType::IsMutable);
		static_assert(!IsHostObject<XType> && !IsHostObject<YType>);
		static_assert(XType::ProviderValue == YType::ProviderValue);
		assert(x.Size() == y.Size());
		if (x.Empty())
			return;
		la::routines::device::AddEqual<XType::ProviderValue>(x.Data(), y.Data(), x.Size(), x.Stride(), y.Stride(), alpha);
	}

	LA_ALWAYS_INLINE void Scale(IsVector auto&& x, const typename std::remove_cvref_t<decltype(x)>::ScalarType alpha) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(XType::IsMutable);
		static_assert(!IsHostObject<XType>);
		if (x.Empty())
			return;
		la::routines::device::Scale<XType::ProviderValue>(x.Data(), x.Size(), x.Stride(), alpha);
	}
}	 // namespace la::device::cblas
