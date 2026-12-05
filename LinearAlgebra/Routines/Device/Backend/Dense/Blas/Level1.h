#pragma once

#include "Routines/Device/Kernels/Dense/Blas/Level1.h"
#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	namespace cublas
	{
		template<typename RealT>
		[[nodiscard]] bool AddEqual(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const std::size_t strideZ, const std::size_t strideX,
									const RealT alpha) noexcept;
		template<typename RealT>
		[[nodiscard]] bool Scale(RealT* const __restrict z, const std::size_t count, const std::size_t strideZ, const RealT alpha) noexcept;

		extern template bool AddEqual(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float) noexcept;
		extern template bool AddEqual(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double) noexcept;

		extern template bool Scale(float* const __restrict, const std::size_t, const std::size_t, const float) noexcept;
		extern template bool Scale(double* const __restrict, const std::size_t, const std::size_t, const double) noexcept;
	}	 // namespace cublas

	template<typename RealT>
	[[nodiscard]] bool AddEqual(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const std::size_t strideZ, const std::size_t strideX,
								const RealT alpha) noexcept;
	template<typename RealT>
	[[nodiscard]] bool Scale(RealT* const __restrict z, const std::size_t count, const std::size_t strideZ, const RealT alpha) noexcept;
	template<typename RealT>
	[[nodiscard]] bool ArgAbsMin(int& argMin, const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept;
	template<typename RealT>
	[[nodiscard]] bool ArgAbsMax(int& argMax, const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept;
	template<typename RealT>
	[[nodiscard]] bool Dot(RealT& result, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count, const std::size_t strideX = 1,
						   const std::size_t strideY = 1) noexcept;
	template<typename RealT>
	[[nodiscard]] bool AbsoluteSum(RealT& result, const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept;
	template<typename RealT>
	[[nodiscard]] bool EuclideanNorm(RealT& norm, const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept;

	extern template bool AddEqual(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float) noexcept;
	extern template bool AddEqual(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double) noexcept;
	extern template bool AddEqual(int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const int) noexcept;
	extern template bool AddEqual(unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t, const std::size_t, const std::size_t,
								  const unsigned char) noexcept;

	extern template bool Scale(float* const __restrict, const std::size_t, const std::size_t, const float) noexcept;
	extern template bool Scale(double* const __restrict, const std::size_t, const std::size_t, const double) noexcept;
	extern template bool Scale(int* const __restrict, const std::size_t, const std::size_t, const int) noexcept;
	extern template bool Scale(unsigned char* const __restrict, const std::size_t, const std::size_t, const unsigned char) noexcept;

	extern template bool ArgAbsMin(int&, const float* const __restrict, const std::size_t, const std::size_t) noexcept;
	extern template bool ArgAbsMin(int&, const double* const __restrict, const std::size_t, const std::size_t) noexcept;

	extern template bool ArgAbsMax(int&, const float* const __restrict, const std::size_t, const std::size_t) noexcept;
	extern template bool ArgAbsMax(int&, const double* const __restrict, const std::size_t, const std::size_t) noexcept;

	extern template bool Dot(float&, const float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	extern template bool Dot(double&, const double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;

	extern template bool AbsoluteSum(float&, const float* const __restrict, const std::size_t, const std::size_t) noexcept;
	extern template bool AbsoluteSum(double&, const double* const __restrict, const std::size_t, const std::size_t) noexcept;

	extern template bool EuclideanNorm(float&, const float* const __restrict, const std::size_t, const std::size_t) noexcept;
	extern template bool EuclideanNorm(double&, const double* const __restrict, const std::size_t, const std::size_t) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	namespace cublas
	{
		template<typename RealT>
		[[nodiscard]] inline bool AddEqual(RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const RealT) noexcept
		{
			LA_FAIL();
			return false;
		}
		template<typename RealT>
		[[nodiscard]] inline bool Scale(RealT* const __restrict, const std::size_t, const std::size_t, const RealT) noexcept
		{
			LA_FAIL();
			return false;
		}
	}	 // namespace cublas

	template<typename RealT>
	[[nodiscard]] inline bool AddEqual(RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool Scale(RealT* const __restrict, const std::size_t, const std::size_t, const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool ArgAbsMin(int&, const RealT* const __restrict, const std::size_t, const std::size_t = 1) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool ArgAbsMax(int&, const RealT* const __restrict, const std::size_t, const std::size_t = 1) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool Dot(RealT&, const RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t = 1, const std::size_t = 1) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool AbsoluteSum(RealT&, const RealT* const __restrict, const std::size_t, const std::size_t = 1) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool EuclideanNorm(RealT&, const RealT* const __restrict, const std::size_t, const std::size_t = 1) noexcept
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
	[[nodiscard]] LA_ALWAYS_INLINE auto Dot(const IsVector auto& x, const IsVector auto& y) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		using RealT = typename XType::ScalarType;
		static_assert(!IsHostObject<XType> && !IsHostObject<YType>);
		static_assert(XType::ProviderValue == YType::ProviderValue);
		LA_ASSUME(x.Size() == y.Size());
		if (x.Empty())
			return RealT { 0 };
		RealT result {};
		if constexpr (XType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::Dot(result, x.Data(), y.Data(), x.Size(), x.Stride(), y.Stride()))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<XType::ProviderValue>();
		return result;
	}

	[[nodiscard]] LA_ALWAYS_INLINE auto EuclideanNorm(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using RealT = typename XType::ScalarType;
		static_assert(!IsHostObject<XType>);
		if (x.Empty())
			return RealT { 0 };
		RealT norm {};
		if constexpr (XType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::EuclideanNorm(norm, x.Data(), x.Size(), x.Stride()))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<XType::ProviderValue>();
		return norm;
	}

	[[nodiscard]] LA_ALWAYS_INLINE auto AbsoluteSum(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using RealT = typename XType::ScalarType;
		static_assert(!IsHostObject<XType>);
		if (x.Empty())
			return RealT { 0 };
		RealT result {};
		if constexpr (XType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::AbsoluteSum(result, x.Data(), x.Size(), x.Stride()))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<XType::ProviderValue>();
		return result;
	}

	LA_ALWAYS_INLINE void ScaledMultiplyAddEqual(IsVector auto&& x, const IsVector auto& y, const typename std::remove_cvref_t<decltype(x)>::ScalarType alpha) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using YType = std::remove_cvref_t<decltype(y)>;
		static_assert(XType::ProviderValue == YType::ProviderValue);
		static_assert(!IsHostObject<XType> && !IsHostObject<YType>);
		LA_ASSUME(x.Size() == y.Size());
		if (x.Empty())
			return;
		if constexpr (XType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::AddEqual(x.Data(), y.Data(), x.Size(), x.Stride(), y.Stride(), alpha))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<XType::ProviderValue>();
	}

	LA_ALWAYS_INLINE void Scale(IsVector auto&& x, const typename std::remove_cvref_t<decltype(x)>::ScalarType alpha) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(!IsHostObject<XType>);
		if (x.Empty())
			return;
		if constexpr (XType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::Scale(x.Data(), x.Size(), x.Stride(), alpha))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<XType::ProviderValue>();
	}
}	 // namespace la::device::cblas

#endif
