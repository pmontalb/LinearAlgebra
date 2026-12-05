
#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"
#include "Utilities/Dimensions.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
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
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(IsHostObject<XType> && IsHostObject<YType>);
		LA_ASSUME(x.Size() == y.Size());
#ifdef LA_USE_EIGEN
		return detail::EigenMap(x).dot(detail::EigenMap(y));
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using RealT = typename XType::ScalarType;
		const int n = static_cast<int>(x.Size());
		const int incX = static_cast<int>(x.Stride());
		const int incY = static_cast<int>(y.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			return cblas_ddot(n, x.Data(), incX, y.Data(), incY);
		else if constexpr (std::is_same_v<RealT, float>)
			return cblas_sdot(n, x.Data(), incX, y.Data(), incY);
		else
		{
			if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
				return kernel::Dot(x.Data(), y.Data(), x.Size());
			else if constexpr ((XType::StaticStride != Dynamic && XType::StaticStride > 1) || (YType::StaticStride != Dynamic && YType::StaticStride > 1))
				return kernel::Dot(x.Data(), x.Stride(), y.Data(), y.Stride(), x.Size());
			else if (x.Stride() == 1 && y.Stride() == 1)
				return kernel::Dot(x.Data(), y.Data(), x.Size());
			else
				return kernel::Dot(x.Data(), x.Stride(), y.Data(), y.Stride(), x.Size());
		}
#else
		if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
			return kernel::Dot(x.Data(), y.Data(), x.Size());
		else if constexpr ((XType::StaticStride != Dynamic && XType::StaticStride > 1) || (YType::StaticStride != Dynamic && YType::StaticStride > 1))
			return kernel::Dot(x.Data(), x.Stride(), y.Data(), y.Stride(), x.Size());
		else if (x.Stride() == 1 && y.Stride() == 1)
			return kernel::Dot(x.Data(), y.Data(), x.Size());
		else
			return kernel::Dot(x.Data(), x.Stride(), y.Data(), y.Stride(), x.Size());
#endif
	}

	[[nodiscard]] LA_ALWAYS_INLINE auto EuclideanNorm(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(IsHostObject<XType>);
#ifdef LA_USE_EIGEN
		return detail::EigenMap(x).norm();
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using RealT = typename XType::ScalarType;
		const int n = static_cast<int>(x.Size());
		const int incX = static_cast<int>(x.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			return cblas_dnrm2(n, x.Data(), incX);
		else if constexpr (std::is_same_v<RealT, float>)
			return cblas_snrm2(n, x.Data(), incX);
		else
		{
			if constexpr (XType::StaticStride == 1)
				return kernel::EuclideanNorm(x.Data(), x.Size());
			else if constexpr (XType::StaticStride != Dynamic)
				return kernel::EuclideanNorm(x.Data(), x.Size(), x.Stride());
			else if (x.Stride() == 1)
				return kernel::EuclideanNorm(x.Data(), x.Size());
			else
				return kernel::EuclideanNorm(x.Data(), x.Size(), x.Stride());
		}
#else
		if constexpr (XType::StaticStride == 1)
			return kernel::EuclideanNorm(x.Data(), x.Size());
		else if constexpr (XType::StaticStride != Dynamic)
			return kernel::EuclideanNorm(x.Data(), x.Size(), x.Stride());
		else if (x.Stride() == 1)
			return kernel::EuclideanNorm(x.Data(), x.Size());
		else
			return kernel::EuclideanNorm(x.Data(), x.Size(), x.Stride());
#endif
	}

	[[nodiscard]] LA_ALWAYS_INLINE auto AbsoluteSum(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(IsHostObject<XType>);
#ifdef LA_USE_EIGEN
		return detail::EigenMap(x).cwiseAbs().sum();
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using RealT = typename XType::ScalarType;
		const int n = static_cast<int>(x.Size());
		const int incX = static_cast<int>(x.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			return cblas_dasum(n, x.Data(), incX);
		else if constexpr (std::is_same_v<RealT, float>)
			return cblas_sasum(n, x.Data(), incX);
		else
		{
			if constexpr (XType::StaticStride == 1)
				return kernel::AbsoluteSum(x.Data(), x.Size());
			else if constexpr (XType::StaticStride != Dynamic)
				return kernel::AbsoluteSum(x.Data(), x.Size(), x.Stride());
			else if (x.Stride() == 1)
				return kernel::AbsoluteSum(x.Data(), x.Size());
			else
				return kernel::AbsoluteSum(x.Data(), x.Size(), x.Stride());
		}
#else
		if constexpr (XType::StaticStride == 1)
			return kernel::AbsoluteSum(x.Data(), x.Size());
		else if constexpr (XType::StaticStride != Dynamic)
			return kernel::AbsoluteSum(x.Data(), x.Size(), x.Stride());
		else if (x.Stride() == 1)
			return kernel::AbsoluteSum(x.Data(), x.Size());
		else
			return kernel::AbsoluteSum(x.Data(), x.Size(), x.Stride());
#endif
	}

	LA_ALWAYS_INLINE void ScaledMultiplyAddEqual(IsVector auto&& x, const IsVector auto& y, const typename std::decay_t<decltype(x)>::ScalarType alpha) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(IsHostObject<XType> && IsHostObject<YType>);
		LA_ASSUME(x.Size() == y.Size());
#ifdef LA_USE_EIGEN
		detail::EigenMap(x).noalias() += alpha * detail::EigenMap(y);
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using RealT = typename XType::ScalarType;
		const int n = static_cast<int>(x.Size());
		const int incX = static_cast<int>(x.Stride());
		const int incY = static_cast<int>(y.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			cblas_daxpy(n, alpha, y.Data(), incY, x.Data(), incX);
		else if constexpr (std::is_same_v<RealT, float>)
			cblas_saxpy(n, alpha, y.Data(), incY, x.Data(), incX);
		else
		{
			if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
				kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, x.Size());
			else if constexpr ((XType::StaticStride != Dynamic && XType::StaticStride > 1) || (YType::StaticStride != Dynamic && YType::StaticStride > 1))
				kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, x.Size(), x.Stride(), y.Stride());
			else if (x.Stride() == 1 && y.Stride() == 1)
				kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, x.Size());
			else
				kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, x.Size(), x.Stride(), y.Stride());
		}
#else
		if constexpr (XType::StaticStride == 1 && YType::StaticStride == 1)
			kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, x.Size());
		else if constexpr ((XType::StaticStride != Dynamic && XType::StaticStride > 1) || (YType::StaticStride != Dynamic && YType::StaticStride > 1))
			kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, x.Size(), x.Stride(), y.Stride());
		else if (x.Stride() == 1 && y.Stride() == 1)
			kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, x.Size());
		else
			kernel::ScaledMultiplyAddEqual(x.Data(), y.Data(), alpha, x.Size(), x.Stride(), y.Stride());
#endif
	}

	LA_ALWAYS_INLINE void Scale(IsVector auto&& x, const typename std::decay_t<decltype(x)>::ScalarType alpha) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(IsHostObject<XType>);
#ifdef LA_USE_EIGEN
		detail::EigenMap(x) *= alpha;
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using RealT = typename XType::ScalarType;
		const int n = static_cast<int>(x.Size());
		const int incX = static_cast<int>(x.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			cblas_dscal(n, alpha, x.Data(), incX);
		else if constexpr (std::is_same_v<RealT, float>)
			cblas_sscal(n, alpha, x.Data(), incX);
		else
		{
			if constexpr (XType::StaticStride == 1)
				kernel::Scale(x.Data(), alpha, x.Size());
			else if constexpr (XType::StaticStride != Dynamic)
				kernel::Scale(x.Data(), alpha, x.Size(), x.Stride());
			else if (x.Stride() == 1)
				kernel::Scale(x.Data(), alpha, x.Size());
			else
				kernel::Scale(x.Data(), alpha, x.Size(), x.Stride());
		}
#else
		if constexpr (XType::StaticStride == 1)
			kernel::Scale(x.Data(), alpha, x.Size());
		else if constexpr (XType::StaticStride != Dynamic)
			kernel::Scale(x.Data(), alpha, x.Size(), x.Stride());
		else if (x.Stride() == 1)
			kernel::Scale(x.Data(), alpha, x.Size());
		else
			kernel::Scale(x.Data(), alpha, x.Size(), x.Stride());
#endif
	}
}	 // namespace la::host::cblas
