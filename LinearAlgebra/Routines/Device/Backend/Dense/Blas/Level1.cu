#include "Level1.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <type_traits>

namespace la::routines::cuda
{
	namespace cublas
	{
		template<typename RealT>
		[[nodiscard]] bool AddEqual(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const std::size_t strideZ, const std::size_t strideX,
									const RealT alpha) noexcept
		{
			LA_ASSUME(z != nullptr);
			LA_ASSUME(x != nullptr);
			LA_ASSUME(count > 0);

			const auto& handle = detail::CublasHandle();
			if constexpr (std::is_same_v<RealT, float>)
				cublasSaxpy(handle, static_cast<int>(count), &alpha, x, static_cast<int>(strideX), z, static_cast<int>(strideZ));
			else if constexpr (std::is_same_v<RealT, double>)
				cublasDaxpy(handle, static_cast<int>(count), &alpha, x, static_cast<int>(strideX), z, static_cast<int>(strideZ));
			else
				StaticAssertFail<RealT>();

			return device::cuda::CheckForErrors();
		}

		template<typename RealT>
		[[nodiscard]] bool Scale(RealT* const __restrict z, const std::size_t count, const std::size_t strideZ, const RealT alpha) noexcept
		{
			LA_ASSUME(z != nullptr);
			LA_ASSUME(count > 0);

			const auto& handle = detail::CublasHandle();
			if constexpr (std::is_same_v<RealT, float>)
				cublasSscal(handle, static_cast<int>(count), &alpha, z, static_cast<int>(strideZ));
			else if constexpr (std::is_same_v<RealT, double>)
				cublasDscal(handle, static_cast<int>(count), &alpha, z, static_cast<int>(strideZ));
			else
				StaticAssertFail<RealT>();

			return device::cuda::CheckForErrors();
		}

		template bool AddEqual(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float) noexcept;
		template bool AddEqual(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double) noexcept;

		template bool Scale(float* const __restrict, const std::size_t, const std::size_t, const float) noexcept;
		template bool Scale(double* const __restrict, const std::size_t, const std::size_t, const double) noexcept;
	}	 // namespace cublas

	template<typename RealT>
	[[nodiscard]] bool AddEqual(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const std::size_t strideZ, const std::size_t strideX,
								const RealT alpha) noexcept
	{
		LA_ASSUME(z != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);

		static constexpr std::size_t cublasThreshold = 65536;
		if constexpr (std::is_same_v<RealT, float> || std::is_same_v<RealT, double>)
		{
			if (count > cublasThreshold)
				return cublas::AddEqual(z, x, count, strideZ, strideX, alpha);
		}

		return kernel::AddEqual(z, x, count, strideZ, strideX, alpha);
	}

	template<typename RealT>
	[[nodiscard]] bool Scale(RealT* const __restrict z, const std::size_t count, const std::size_t strideZ, const RealT alpha) noexcept
	{
		LA_ASSUME(z != nullptr);
		LA_ASSUME(count > 0);

		static constexpr std::size_t cublasThreshold = 65536;
		if constexpr (std::is_same_v<RealT, float> || std::is_same_v<RealT, double>)
		{
			if (count > cublasThreshold)
				return cublas::Scale(z, count, strideZ, alpha);
		}

		return kernel::Scale(z, count, strideZ, alpha);
	}

	template<typename RealT>
	[[nodiscard]] bool ArgAbsMin(int& argMin, const RealT* const __restrict x, const std::size_t count, const std::size_t strideX) noexcept
	{
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		const auto& handle = detail::CublasHandle();

		if constexpr (std::is_same_v<RealT, float>)
			cublasIsamin(handle, static_cast<int>(count), x, static_cast<int>(strideX), &argMin);
		else if constexpr (std::is_same_v<RealT, double>)
			cublasIdamin(handle, static_cast<int>(count), x, static_cast<int>(strideX), &argMin);
		else
			StaticAssertFail<RealT>();

		// cublasI<t>amin uses 1-indexed array
		--argMin;
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool ArgAbsMax(int& argMax, const RealT* const __restrict x, const std::size_t count, const std::size_t strideX) noexcept
	{
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		const auto& handle = detail::CublasHandle();

		if constexpr (std::is_same_v<RealT, float>)
			cublasIsamax(handle, static_cast<int>(count), x, static_cast<int>(strideX), &argMax);
		else if constexpr (std::is_same_v<RealT, double>)
			cublasIdamax(handle, static_cast<int>(count), x, static_cast<int>(strideX), &argMax);
		else
			StaticAssertFail<RealT>();

		// cublasI<t>amax uses 1-indexed array
		--argMax;
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool Dot(RealT& result, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count, const std::size_t strideX,
						   const std::size_t strideY) noexcept
	{
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(count > 0);
		const auto& handle = detail::CublasHandle();

		if constexpr (std::is_same_v<RealT, float>)
			cublasSdot(handle, static_cast<int>(count), x, static_cast<int>(strideX), y, static_cast<int>(strideY), &result);
		else if constexpr (std::is_same_v<RealT, double>)
			cublasDdot(handle, static_cast<int>(count), x, static_cast<int>(strideX), y, static_cast<int>(strideY), &result);
		else
			StaticAssertFail<RealT>();

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool AbsoluteSum(RealT& result, const RealT* const __restrict x, const std::size_t count, const std::size_t strideX) noexcept
	{
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		const auto& handle = detail::CublasHandle();

		if constexpr (std::is_same_v<RealT, float>)
			cublasSasum(handle, static_cast<int>(count), x, static_cast<int>(strideX), &result);
		else if constexpr (std::is_same_v<RealT, double>)
			cublasDasum(handle, static_cast<int>(count), x, static_cast<int>(strideX), &result);
		else
			StaticAssertFail<RealT>();

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool EuclideanNorm(RealT& norm, const RealT* const __restrict x, const std::size_t count, const std::size_t strideX) noexcept
	{
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		const auto& handle = detail::CublasHandle();

		if constexpr (std::is_same_v<RealT, float>)
			cublasSnrm2(handle, static_cast<int>(count), x, static_cast<int>(strideX), &norm);
		else if constexpr (std::is_same_v<RealT, double>)
			cublasDnrm2(handle, static_cast<int>(count), x, static_cast<int>(strideX), &norm);
		else
			StaticAssertFail<RealT>();

		return device::cuda::CheckForErrors();
	}

	template bool AddEqual(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float) noexcept;
	template bool AddEqual(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double) noexcept;
	template bool AddEqual(int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const int) noexcept;
	template bool AddEqual(unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t, const std::size_t, const std::size_t,
						   const unsigned char) noexcept;

	template bool Scale(float* const __restrict, const std::size_t, const std::size_t, const float) noexcept;
	template bool Scale(double* const __restrict, const std::size_t, const std::size_t, const double) noexcept;
	template bool Scale(int* const __restrict, const std::size_t, const std::size_t, const int) noexcept;
	template bool Scale(unsigned char* const __restrict, const std::size_t, const std::size_t, const unsigned char) noexcept;

	template bool ArgAbsMin(int&, const float* const __restrict, const std::size_t, const std::size_t) noexcept;
	template bool ArgAbsMin(int&, const double* const __restrict, const std::size_t, const std::size_t) noexcept;

	template bool ArgAbsMax(int&, const float* const __restrict, const std::size_t, const std::size_t) noexcept;
	template bool ArgAbsMax(int&, const double* const __restrict, const std::size_t, const std::size_t) noexcept;

	template bool Dot(float&, const float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	template bool Dot(double&, const double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;

	template bool AbsoluteSum(float&, const float* const __restrict, const std::size_t, const std::size_t) noexcept;
	template bool AbsoluteSum(double&, const double* const __restrict, const std::size_t, const std::size_t) noexcept;

	template bool EuclideanNorm(float&, const float* const __restrict, const std::size_t, const std::size_t) noexcept;
	template bool EuclideanNorm(double&, const double* const __restrict, const std::size_t, const std::size_t) noexcept;
}	 // namespace la::routines::cuda
