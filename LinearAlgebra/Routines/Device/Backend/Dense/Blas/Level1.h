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
			assert(false);
			return false;
		}
		template<typename RealT>
		[[nodiscard]] inline bool Scale(RealT* const __restrict, const std::size_t, const std::size_t, const RealT) noexcept
		{
			assert(false);
			return false;
		}
	}	 // namespace cublas

	template<typename RealT>
	[[nodiscard]] inline bool AddEqual(RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const RealT) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool Scale(RealT* const __restrict, const std::size_t, const std::size_t, const RealT) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool ArgAbsMin(int&, const RealT* const __restrict, const std::size_t, const std::size_t = 1) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool ArgAbsMax(int&, const RealT* const __restrict, const std::size_t, const std::size_t = 1) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool Dot(RealT&, const RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t = 1, const std::size_t = 1) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool AbsoluteSum(RealT&, const RealT* const __restrict, const std::size_t, const std::size_t = 1) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool EuclideanNorm(RealT&, const RealT* const __restrict, const std::size_t, const std::size_t = 1) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
