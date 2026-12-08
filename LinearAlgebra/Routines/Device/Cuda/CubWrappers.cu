
#include "CubWrappers.h"
#include "DeviceManager.cuh"
#include "IgnoreWarning.h"

#if defined(__GNUC__) && !defined(__clang__)
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wmaybe-uninitialized")
#endif

#include <cub/cub.cuh>
#include <limits>

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool Sum(RealT& sum, const RealT* const __restrict data, const std::size_t count) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		RealT* output = nullptr;
		if (cudaMalloc(&output, sizeof(RealT)) != cudaSuccess)
			return false;

		void* cache = nullptr;
		std::size_t cacheSizeBytes = 0;
		cub::DeviceReduce::Sum(cache, cacheSizeBytes, data, output, count);
		cudaMalloc(&cache, cacheSizeBytes);
		cub::DeviceReduce::Sum(cache, cacheSizeBytes, data, output, count);

		cudaMemcpy(&sum, output, sizeof(RealT), cudaMemcpyDeviceToHost);

		cudaFree(cache);
		cudaFree(output);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool Min(RealT& min, const RealT* const __restrict data, const std::size_t count) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		RealT* output = nullptr;
		if (cudaMalloc(&output, sizeof(RealT)) != cudaSuccess)
			return false;

		void* cache = nullptr;
		std::size_t cacheSizeBytes = 0;
		cub::DeviceReduce::Min(cache, cacheSizeBytes, data, output, count);
		cudaMalloc(&cache, cacheSizeBytes);
		cub::DeviceReduce::Min(cache, cacheSizeBytes, data, output, count);

		cudaMemcpy(&min, output, sizeof(RealT), cudaMemcpyDeviceToHost);

		cudaFree(cache);
		cudaFree(output);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool Max(RealT& max, const RealT* const __restrict data, const std::size_t count) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		RealT* output = nullptr;
		if (cudaMalloc(&output, sizeof(RealT)) != cudaSuccess)
			return false;

		void* cache = nullptr;
		std::size_t cacheSizeBytes = 0;
		cub::DeviceReduce::Max(cache, cacheSizeBytes, data, output, count);
		cudaMalloc(&cache, cacheSizeBytes);
		cub::DeviceReduce::Max(cache, cacheSizeBytes, data, output, count);

		cudaMemcpy(&max, output, sizeof(RealT), cudaMemcpyDeviceToHost);

		cudaFree(cache);
		cudaFree(output);
		return device::cuda::CheckForErrors();
	}

	namespace detail
	{
		struct Abs
		{
			template<typename T>
			__host__ __device__ __forceinline__ T operator()(const T& a) const
			{
				return a > 0 ? a : -a;
			}
		};

		struct AbsMin
		{
			template<typename T>
			__host__ __device__ __forceinline__ T operator()(const T& a, const T& b) const
			{
				const T aa = Abs()(a);
				const T bb = Abs()(b);
				return (aa < bb) ? aa : bb;
			}
		};

		struct AbsMax
		{
			template<typename T>
			__host__ __device__ __forceinline__ T operator()(const T& a, const T& b) const
			{
				const T aa = Abs()(a);
				const T bb = Abs()(b);
				return (aa > bb) ? aa : bb;
			}
		};
	}	 // namespace detail

	template<typename RealT>
	[[nodiscard]] bool AbsMin(RealT& min, const RealT* const __restrict data, const std::size_t count) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		RealT* output = nullptr;
		if (cudaMalloc(&output, sizeof(RealT)) != cudaSuccess)
			return false;

		void* cache = nullptr;
		std::size_t cacheSizeBytes = 0;
		cub::DeviceReduce::Reduce(cache, cacheSizeBytes, data, output, count, detail::AbsMin {}, std::numeric_limits<RealT>::max());
		cudaMalloc(&cache, cacheSizeBytes);
		cub::DeviceReduce::Reduce(cache, cacheSizeBytes, data, output, count, detail::AbsMin {}, std::numeric_limits<RealT>::max());

		cudaMemcpy(&min, output, sizeof(RealT), cudaMemcpyDeviceToHost);

		cudaFree(cache);
		cudaFree(output);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool AbsMax(RealT& max, const RealT* const __restrict data, const std::size_t count) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		RealT* output = nullptr;
		if (cudaMalloc(&output, sizeof(RealT)) != cudaSuccess)
			return false;

		void* cache = nullptr;
		std::size_t cacheSizeBytes = 0;
		cub::DeviceReduce::Reduce(cache, cacheSizeBytes, data, output, count, detail::AbsMax {}, RealT(0));
		cudaMalloc(&cache, cacheSizeBytes);
		cub::DeviceReduce::Reduce(cache, cacheSizeBytes, data, output, count, detail::AbsMax {}, RealT(0));

		cudaMemcpy(&max, output, sizeof(RealT), cudaMemcpyDeviceToHost);

		cudaFree(cache);
		cudaFree(output);
		return device::cuda::CheckForErrors();
	}

	template bool Sum(float&, const float* const __restrict, const std::size_t) noexcept;
	template bool Sum(double&, const double* const __restrict, const std::size_t) noexcept;
	template bool Sum(int&, const int* const __restrict, const std::size_t) noexcept;
	template bool Sum(unsigned char&, const unsigned char* const __restrict, const std::size_t) noexcept;

	template bool Min(float&, const float* const __restrict, const std::size_t) noexcept;
	template bool Min(double&, const double* const __restrict, const std::size_t) noexcept;
	template bool Min(int&, const int* const __restrict, const std::size_t) noexcept;
	template bool Min(unsigned char&, const unsigned char* const __restrict, const std::size_t) noexcept;

	template bool Max(float&, const float* const __restrict, const std::size_t) noexcept;
	template bool Max(double&, const double* const __restrict, const std::size_t) noexcept;
	template bool Max(int&, const int* const __restrict, const std::size_t) noexcept;
	template bool Max(unsigned char&, const unsigned char* const __restrict, const std::size_t) noexcept;

	template bool AbsMin(float&, const float* const __restrict, const std::size_t) noexcept;
	template bool AbsMin(double&, const double* const __restrict, const std::size_t) noexcept;
	template bool AbsMin(int&, const int* const __restrict, const std::size_t) noexcept;
	template bool AbsMin(unsigned char&, const unsigned char* const __restrict, const std::size_t) noexcept;

	template bool AbsMax(float&, const float* const __restrict, const std::size_t) noexcept;
	template bool AbsMax(double&, const double* const __restrict, const std::size_t) noexcept;
	template bool AbsMax(int&, const int* const __restrict, const std::size_t) noexcept;
	template bool AbsMax(unsigned char&, const unsigned char* const __restrict, const std::size_t) noexcept;
}	 // namespace la::routines::cuda

#if defined(__GNUC__) && !defined(__clang__)
__STOP_IGNORING_WARNINGS__
#endif
