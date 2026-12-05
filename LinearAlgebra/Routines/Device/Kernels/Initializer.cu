
#include "Initializer.h"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <algorithm>

namespace la::routines::cuda
{
	namespace kernels
	{
		template<typename T>
		__global__ void Fill(T* const __restrict__ ptr, const std::size_t size, const T value)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			for (auto i = tid; i < size; i += step)
				ptr[i] = value;
		}

		template<typename T>
		__global__ void Reciprocal(T* const __restrict__ ptr, const std::size_t size)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			constexpr auto one = T(1);
			for (auto i = tid; i < size; i += step)
				ptr[i] = one / ptr[i];
		}

		template<typename T>
		__global__ void LinSpace(T* const __restrict__ ptr, const std::size_t size, const T x0, const T dx)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			for (auto i = tid; i < size; i += step)
				ptr[i] = x0 + static_cast<T>(i) * dx;
		}

		template<typename T>
		__global__ void Eye(T* const __restrict__ A, const std::size_t nRows, const std::size_t nCols, const std::size_t ld)
		{
			const auto i = blockDim.x * blockIdx.x + threadIdx.x;
			const auto j = blockDim.y * blockIdx.y + threadIdx.y;

			constexpr auto one = T(1);
			constexpr auto zero = T(0);
			if (i < nRows && j < nCols)
				A[i + ld * j] = (i == j) ? one : zero;
		}
	}	 // namespace kernels

	template<typename RealT>
	[[nodiscard]] bool Copy(RealT* const __restrict dest, const RealT* const __restrict source, const std::size_t count) noexcept
	{
		LA_ASSUME(dest != nullptr);
		LA_ASSUME(source != nullptr);
		LA_ASSUME(count > 0);
		cudaMemcpy(dest, source, count * sizeof(RealT), cudaMemcpyDefault);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool Zero(RealT* const __restrict data, const std::size_t count) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		cudaMemsetAsync(data, 0, count * sizeof(RealT));
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool Fill(RealT* const __restrict data, const RealT value, const std::size_t count) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		static constexpr unsigned int blockSize = 256;
		const auto nBlocks = static_cast<unsigned int>(std::min<std::size_t>((count + blockSize - 1) / blockSize, 4096));
		kernels::Fill<<<nBlocks, blockSize>>>(data, count, value);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool Reciprocal(RealT* const __restrict data, const std::size_t count) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		static constexpr unsigned int blockSize = 256;
		const auto nBlocks = static_cast<unsigned int>(std::min<std::size_t>((count + blockSize - 1) / blockSize, 4096));
		kernels::Reciprocal<<<nBlocks, blockSize>>>(data, count);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool LinSpace(RealT* const __restrict data, const RealT x0, const RealT x1, const std::size_t count) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		if (count == 1)
			return Fill(data, x0, 1);

		static constexpr unsigned int blockSize = 256;
		const auto nBlocks = static_cast<unsigned int>(std::min<std::size_t>((count + blockSize - 1) / blockSize, 4096));
		const auto dx = static_cast<RealT>((x1 - x0) / static_cast<RealT>(count - 1));
		kernels::LinSpace<<<nBlocks, blockSize>>>(data, count, x0, dx);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool Eye(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		static constexpr dim3 blockDim(16, 16);
		const dim3 gridDim { static_cast<unsigned>((nRows + 15u) / 16u), static_cast<unsigned>((nCols + 15u) / 16u) };
		kernels::Eye<<<gridDim, blockDim>>>(data, nRows, nCols, ld);
		return device::cuda::CheckForErrors();
	}

	// explicit template instantiations
	template bool Copy(float* const __restrict, const float* const __restrict, const std::size_t) noexcept;
	template bool Copy(double* const __restrict, const double* const __restrict, const std::size_t) noexcept;
	template bool Copy(int* const __restrict, const int* const __restrict, const std::size_t) noexcept;
	template bool Copy(unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t) noexcept;

	template bool Zero(float* const __restrict, const std::size_t) noexcept;
	template bool Zero(double* const __restrict, const std::size_t) noexcept;
	template bool Zero(int* const __restrict, const std::size_t) noexcept;
	template bool Zero(unsigned char* const __restrict, const std::size_t) noexcept;

	template bool Fill(float* const __restrict, const float, const std::size_t) noexcept;
	template bool Fill(double* const __restrict, const double, const std::size_t) noexcept;
	template bool Fill(int* const __restrict, const int, const std::size_t) noexcept;
	template bool Fill(unsigned char* const __restrict, const unsigned char, const std::size_t) noexcept;

	template bool Reciprocal(float* const __restrict, const std::size_t) noexcept;
	template bool Reciprocal(double* const __restrict, const std::size_t) noexcept;
	template bool Reciprocal(int* const __restrict, const std::size_t) noexcept;
	template bool Reciprocal(unsigned char* const __restrict, const std::size_t) noexcept;

	template bool LinSpace(float* const __restrict, const float, const float, const std::size_t) noexcept;
	template bool LinSpace(double* const __restrict, const double, const double, const std::size_t) noexcept;
	template bool LinSpace(int* const __restrict, const int, const int, const std::size_t) noexcept;
	template bool LinSpace(unsigned char* const __restrict, const unsigned char, const unsigned char, const std::size_t) noexcept;

	template bool Eye(float* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	template bool Eye(double* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	template bool Eye(int* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	template bool Eye(unsigned char* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
}	 // namespace la::routines::cuda
