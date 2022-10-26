
#include "CubWrappers.h"
#include "MemoryManager.h"

#include "DeviceManager.cuh"

#include <cub/cub.cuh>

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	[[nodiscard]] bool Sum(typename DomainTraits<DomainT>::Type& sum, const MemoryBuffer<DomainT>& buffer) noexcept
	{
		MemoryBuffer<DomainT> output { 0x0, 1 };
		if (!Alloc(output))
			return false;

		void* cache = nullptr;
		std::size_t cacheSizeBytes = 0;
		cub::DeviceReduce::Sum(cache, cacheSizeBytes, buffer.GetPointer(), output.GetPointer(), buffer.size);
		cudaMalloc(&cache, cacheSizeBytes);
		cub::DeviceReduce::Sum(cache, cacheSizeBytes, buffer.GetPointer(), output.GetPointer(), buffer.size);

		cudaMemcpy(&sum, output.GetPointer(), sizeof(typename DomainTraits<DomainT>::Type), cudaMemcpyDeviceToHost);

		cudaFree(cache);
		if (!Free(output))
			return false;

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Min(typename DomainTraits<DomainT>::Type& min, const MemoryBuffer<DomainT>& buffer) noexcept
	{
		MemoryBuffer<DomainT> output { 0x0, 1 };
		if (!Alloc(output))
			return false;

		void* cache = nullptr;
		std::size_t cacheSizeBytes = 0;
		cub::DeviceReduce::Min(cache, cacheSizeBytes, buffer.GetPointer(), output.GetPointer(), buffer.size);
		cudaMalloc(&cache, cacheSizeBytes);
		cub::DeviceReduce::Min(cache, cacheSizeBytes, buffer.GetPointer(), output.GetPointer(), buffer.size);

		cudaMemcpy(&min, output.GetPointer(), sizeof(typename DomainTraits<DomainT>::Type), cudaMemcpyDeviceToHost);

		cudaFree(cache);
		if (!Free(output))
			return false;

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Max(typename DomainTraits<DomainT>::Type& max, const MemoryBuffer<DomainT>& buffer) noexcept
	{
		MemoryBuffer<DomainT> output { 0x0, 1 };
		if (!Alloc(output))
			return false;

		void* cache = nullptr;
		std::size_t cacheSizeBytes = 0;
		cub::DeviceReduce::Max(cache, cacheSizeBytes, buffer.GetPointer(), output.GetPointer(), buffer.size);
		cudaMalloc(&cache, cacheSizeBytes);
		cub::DeviceReduce::Max(cache, cacheSizeBytes, buffer.GetPointer(), output.GetPointer(), buffer.size);

		cudaMemcpy(&max, output.GetPointer(), sizeof(typename DomainTraits<DomainT>::Type), cudaMemcpyDeviceToHost);

		cudaFree(cache);
		if (!Free(output))
			return false;
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool MinMax(typename DomainTraits<DomainT>::Type& min, typename DomainTraits<DomainT>::Type& max, const MemoryBuffer<DomainT>& buffer) noexcept
	{
		// nothing native to handle this case
		if (!Min(min, buffer))
			return false;
		if (!Max(max, buffer))
			return false;
		return true;
	}

	namespace detail
	{
		struct Abs
		{
			template <typename T>
			__host__ __device__ __forceinline__ T operator()(const T &a) const
			{
				return a > 0 ? a : -a;
			}
		};

		struct AbsMin
		{
			template <typename T>
			__host__ __device__ __forceinline__ T operator()(const T &a, const T &b) const
			{
				return CUB_MIN(Abs()(a), Abs()(b));
			}
		};
		struct AbsMax
		{
			template <typename T>
			__host__ __device__ __forceinline__ T operator()(const T &a, const T &b) const
			{
				return CUB_MAX(Abs()(a), Abs()(b));
			}
		};
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool AbsMin(typename DomainTraits<DomainT>::Type& min, const MemoryBuffer<DomainT>& buffer) noexcept
	{
		MemoryBuffer<DomainT> output { 0x0, 1 };
		if (!Alloc(output))
			return false;

		void* cache = nullptr;
		std::size_t cacheSizeBytes = 0;
		cub::DeviceReduce::Reduce(cache, cacheSizeBytes, buffer.GetPointer(), output.GetPointer(), buffer.size, detail::AbsMin{}, std::numeric_limits<typename DomainTraits<DomainT>::Type>::max());
		cudaMalloc(&cache, cacheSizeBytes);
		cub::DeviceReduce::Reduce(cache, cacheSizeBytes, buffer.GetPointer(), output.GetPointer(), buffer.size, detail::AbsMin{}, std::numeric_limits<typename DomainTraits<DomainT>::Type>::max());

		cudaMemcpy(&min, output.GetPointer(), sizeof(typename DomainTraits<DomainT>::Type), cudaMemcpyDeviceToHost);

		cudaFree(cache);
		if (!Free(output))
			return false;

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool AbsMax(typename DomainTraits<DomainT>::Type& min, const MemoryBuffer<DomainT>& buffer) noexcept
	{
		MemoryBuffer<DomainT> output { 0x0, 1 };
		if (!Alloc(output))
			return false;

		void* cache = nullptr;
		std::size_t cacheSizeBytes = 0;
		cub::DeviceReduce::Reduce(cache, cacheSizeBytes, buffer.GetPointer(), output.GetPointer(), buffer.size, detail::AbsMax{}, typename DomainTraits<DomainT>::Type(0));
		cudaMalloc(&cache, cacheSizeBytes);
		cub::DeviceReduce::Reduce(cache, cacheSizeBytes, buffer.GetPointer(), output.GetPointer(), buffer.size, detail::AbsMax{}, typename DomainTraits<DomainT>::Type(0));

		cudaMemcpy(&min, output.GetPointer(), sizeof(typename DomainTraits<DomainT>::Type), cudaMemcpyDeviceToHost);

		cudaFree(cache);
		if (!Free(output))
			return false;

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool AbsMinMax(typename DomainTraits<DomainT>::Type& min, typename DomainTraits<DomainT>::Type& max, const MemoryBuffer<DomainT>& buffer) noexcept
	{
		// nothing native to handle this case
		if (!AbsMin(min, buffer))
			return false;
		if (!AbsMax(max, buffer))
			return false;
		return true;
	}

	REGISTER_TEMPLATE_RETX_1(, Sum, const MemoryBuffer, );
	REGISTER_TEMPLATE_RETX_1(, Min, const MemoryBuffer, );
	REGISTER_TEMPLATE_RETX_1(, Max, const MemoryBuffer, );
	REGISTER_TEMPLATE_RETXX_1(, MinMax, const MemoryBuffer, );
	REGISTER_TEMPLATE_RETX_1(, AbsMin, const MemoryBuffer, );
	REGISTER_TEMPLATE_RETX_1(, AbsMax, const MemoryBuffer, );
	REGISTER_TEMPLATE_RETXX_1(, AbsMinMax, const MemoryBuffer, );
}	 // namespace la::routines::cuda
