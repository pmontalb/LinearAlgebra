
#include "DeviceManager.cuh"
#include "DeviceTraits.cuh"
#include "Initializer.h"

namespace la::routines::cuda
{
	namespace kernels
	{
		template<typename T>
		__global__ void Fill(T* ptr, const std::size_t size, const T value)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			for (auto i = tid; i < size; i += step)
				ptr[i] = value;
		}

		template<typename T>
		__global__ void Reciprocal(T* ptr, const std::size_t size)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			constexpr auto one = T(1);
			for (auto i = tid; i < size; i += step)
				ptr[i] = one / ptr[i];
		}

		template<typename T>
		__global__ void LinSpace(T* ptr, const std::size_t size, const T x0, const T dx)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			for (auto i = tid; i < size; i += step)
				ptr[i] = x0 + i * dx;
		}

		template<typename T>
		__global__ void Eye(T* A, const std::size_t nRows)
		{
			const auto i = blockDim.x * blockIdx.x + threadIdx.x;
			const auto j = blockDim.y * blockIdx.y + threadIdx.y;

			constexpr auto one = T(1);
			constexpr auto zero = T(0);
			if (j < nRows && i < nRows)
			{
				if (i == j)
					A[i + nRows * j] = one;
				else
					A[i + nRows * j] = zero;
			}
		}

		template<typename T>
		__global__ void OneUpperTriangular(T* A, const std::size_t nRows)
		{
			const auto i = blockDim.x * blockIdx.x + threadIdx.x;
			const auto j = blockDim.y * blockIdx.y + threadIdx.y;

			constexpr auto one = T(1);
			constexpr auto zero = T(0);
			if (j < nRows && i < nRows)
			{
				if (i <= j)
					A[i + nRows * j] = one;
				else
					A[i + nRows * j] = zero;
			}
		}
	}	 // namespace kernels

	template<MathDomain DomainT>
	[[nodiscard]] bool Copy(MemoryBuffer<DomainT>& dest, const MemoryBuffer<DomainT>& source)
	{
		cudaMemcpy(dest.GetPointer(), source.GetPointer(), dest.TotalSize(), cudaMemcpyDefault);
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Zero(MemoryBuffer<DomainT>& buffer) noexcept
	{
		// NOLINTNEXTLINE
		cudaMemsetAsync(buffer.GetPointer(), 0, buffer.TotalSize());
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Fill(MemoryBuffer<DomainT>& buffer, const typename DomainTraits<DomainT>::Type value) noexcept
	{
		static constexpr auto traits = device::cuda::DeviceTraits<DomainT> {};
		kernels::Fill<<<traits.nBlocks, traits.nThreadsPerBlock>>>(buffer.GetPointer(), buffer.size, value);
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Reciprocal(MemoryBuffer<DomainT>& buffer) noexcept
	{
		static constexpr auto traits = device::cuda::DeviceTraits<DomainT> {};
		kernels::Reciprocal<<<traits.nBlocks, traits.nThreadsPerBlock>>>(buffer.GetPointer(), buffer.size);
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool LinSpace(MemoryBuffer<DomainT>& buffer, const typename DomainTraits<DomainT>::Type x0, const typename DomainTraits<DomainT>::Type x1) noexcept
	{
		static constexpr auto traits = device::cuda::DeviceTraits<DomainT> {};

		const auto dx = static_cast<typename DomainTraits<DomainT>::Type>((x1 - x0) / static_cast<typename DomainTraits<DomainT>::Type>(buffer.size - 1));
		kernels::LinSpace<<<traits.nBlocks, traits.nThreadsPerBlock>>>(buffer.GetPointer(), buffer.size, x0, dx);
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Eye(MemoryTile<DomainT>& buffer) noexcept
	{
		static constexpr dim3 blockDim(16, 16);
		const dim3 gridDim { static_cast<unsigned>((buffer.nRows + 15u) / 16), static_cast<unsigned>(buffer.nRows + 15) / 16 };
		kernels::Eye<<<blockDim, gridDim>>>(buffer.GetPointer(), buffer.nRows);
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool OneUpperTriangular(MemoryTile<DomainT>& buffer) noexcept
	{
		static constexpr dim3 blockDim(16, 16);
		const dim3 gridDim { static_cast<unsigned>((buffer.nRows + 15u) / 16), static_cast<unsigned>(buffer.nRows + 15) / 16 };
		kernels::OneUpperTriangular<<<blockDim, gridDim>>>(buffer.GetPointer(), buffer.nRows);
		return device::cuda::CheckForErrors();
	}

	// explicit template instantiations
	REGISTER_TEMPLATE_2(, Copy, MemoryBuffer, const MemoryBuffer,);
	REGISTER_TEMPLATE(, Zero, MemoryBuffer,);
	REGISTER_TEMPLATE_1_1(, Fill, MemoryBuffer,);
	REGISTER_TEMPLATE(, Reciprocal, MemoryBuffer,);
	REGISTER_TEMPLATE_1_2(, LinSpace, MemoryBuffer,);
	REGISTER_TEMPLATE(, Eye, MemoryTile,);
	REGISTER_TEMPLATE(, OneUpperTriangular, MemoryTile,);

}	 // namespace la::routines::cuda
