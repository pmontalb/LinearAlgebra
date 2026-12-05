
#include "Random.h"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <curand_kernel.h>

namespace la::routines::cuda
{
	// https://docs.nvidia.com/cuda/curand/device-api-overview.html#device-api-example
	namespace kernels
	{
		template<typename T>
		__global__ void SetUp(curandState* state, const unsigned seed)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			curand_init(seed, tid, 0, &state[tid]);
		}

		template<typename T>
		__global__ void RandUniform(T* const __restrict__ ptr, curandState* state, const std::size_t size)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			auto localState = state[tid];

			for (auto i = tid; i < size; i += step)
			{
				if constexpr (std::is_same_v<T, double>)
					ptr[i] = static_cast<T>(curand_uniform_double(&localState));
				else
					ptr[i] = static_cast<T>(curand_uniform(&localState));
			}

			state[tid] = localState;
		}

		namespace detail
		{
			template<typename T>
			struct Traits;

			template<>
			struct Traits<float>
			{
				using vectorizedType = float2;
			};
			template<>
			struct Traits<int>: Traits<float>
			{
			};
			template<>
			struct Traits<unsigned char>: Traits<float>
			{
			};

			template<>
			struct Traits<double>
			{
				using vectorizedType = double2;
			};
		}	 // namespace detail

		template<typename T>
		__global__ void RandNormal(T* const __restrict__ ptr, curandState* state, const std::size_t size)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			auto localState = state[tid];

			typename detail::Traits<T>::vectorizedType randOut;
			for (auto i = tid; i < (size + 1ul) / 2ul; i += step)
			{
				if constexpr (std::is_same_v<T, double>)
					randOut = curand_normal2_double(&localState);
				else
					randOut = curand_normal2(&localState);

				ptr[2 * i] = static_cast<T>(randOut.x);
				if (2 * i + 1 < size)
					ptr[2 * i + 1] = static_cast<T>(randOut.y);
			}

			state[tid] = localState;
		}

		template<typename T>
		__device__ void Swap(T* ptr, const std::size_t i, const std::size_t j)
		{
			const T tmp = ptr[i];
			ptr[i] = ptr[j];
			ptr[j] = tmp;
		}

		template<typename T>
		__global__ void RandShuffle(T* const __restrict__ ptr, curandState* state, const std::size_t size)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			auto localState = state[tid];

			for (auto i = tid; i < size; i += step)
			{
				const auto newIndex = curand(&localState) % (i + 1);
				Swap(ptr, i, newIndex);
			}

			state[tid] = localState;
		}

		template<typename T>
		__global__ void RandShufflePair(T* const __restrict__ ptr1, T* const __restrict__ ptr2, curandState* state, const std::size_t size)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			auto localState = state[tid];

			for (auto i = tid; i < size; i += step)
			{
				const auto newIndex = curand(&localState) % (i + 1);
				Swap(ptr1, i, newIndex);
				Swap(ptr2, i, newIndex);
			}

			state[tid] = localState;
		}

		template<typename T>
		__global__ void RandShuffleColumns(T* const __restrict__ ptr, curandState* state, const std::size_t nRows, const std::size_t nCols, const std::size_t leadingDimension)
		{
			__shared__ std::size_t sNewIndex;
			auto localState = state[0];

			for (std::size_t j = nCols; j > 1; --j)
			{
				const std::size_t col = j - 1;
				if (threadIdx.x == 0)
					sNewIndex = curand(&localState) % (col + 1);
				__syncthreads();

				const std::size_t newIndex = sNewIndex;
				if (newIndex != col)
				{
					const auto offset = col * leadingDimension;
					const auto newOffset = newIndex * leadingDimension;
					for (std::size_t i = threadIdx.x; i < nRows; i += blockDim.x)
						Swap(ptr, i + offset, i + newOffset);
				}
				__syncthreads();
			}

			if (threadIdx.x == 0)
				state[0] = localState;
		}

		template<typename T>
		__global__ void RandShuffleColumnsPair(T* const __restrict__ ptr1, T* const __restrict__ ptr2, curandState* state, const std::size_t nRows1, const std::size_t ld1,
											   const std::size_t nRows2, const std::size_t ld2, const std::size_t nCols)
		{
			__shared__ std::size_t sNewIndex;
			auto localState = state[0];

			for (std::size_t j = nCols; j > 1; --j)
			{
				const std::size_t col = j - 1;
				if (threadIdx.x == 0)
					sNewIndex = curand(&localState) % (col + 1);
				__syncthreads();

				const std::size_t newIndex = sNewIndex;
				if (newIndex != col)
				{
					std::size_t offset = col * ld1;
					std::size_t newOffset = newIndex * ld1;
					for (std::size_t i = threadIdx.x; i < nRows1; i += blockDim.x)
						Swap(ptr1, i + offset, i + newOffset);

					offset = col * ld2;
					newOffset = newIndex * ld2;
					for (std::size_t i = threadIdx.x; i < nRows2; i += blockDim.x)
						Swap(ptr2, i + offset, i + newOffset);
				}
				__syncthreads();
			}

			if (threadIdx.x == 0)
				state[0] = localState;
		}
	}	 // namespace kernels

	namespace detail
	{
		inline void GetBestDimension(dim3& block, dim3& grid, const std::size_t nBlocks, const std::size_t problemDimension)
		{
			int device;
			cudaGetDevice(&device);

			cudaDeviceProp deviceProperties;
			cudaGetDeviceProperties(&deviceProperties, device);

			block.x = static_cast<unsigned int>(nBlocks);
			grid.x = static_cast<unsigned int>((problemDimension + nBlocks - 1) / nBlocks);

			const unsigned blocksPerSM = 10;
			const int& numSMs = deviceProperties.multiProcessorCount;

			while (grid.x > 2 * blocksPerSM * static_cast<unsigned>(numSMs))
				grid.x >>= 1;
		}
	}	 // namespace detail

	template<typename RealT>
	[[nodiscard]] bool RandUniform(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		static constexpr auto nBlocks = 64;
		dim3 block;
		dim3 grid;
		detail::GetBestDimension(block, grid, nBlocks, count);

		curandState* states = nullptr;
		cudaMalloc(&states, grid.x * block.x * sizeof(curandState));
		kernels::SetUp<RealT><<<grid, block>>>(states, seed);
		kernels::RandUniform<RealT><<<grid, block>>>(data, states, count);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool RandNormal(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);

		static constexpr auto nBlocks = 64;
		dim3 block;
		dim3 grid;
		detail::GetBestDimension(block, grid, nBlocks, count);

		curandState* states = nullptr;
		cudaMalloc(&states, grid.x * block.x * sizeof(curandState));
		kernels::SetUp<RealT><<<grid, block>>>(states, seed);
		kernels::RandNormal<RealT><<<grid, block>>>(data, states, count);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool RandShuffle(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(count > 0);
		if (count <= 1)
			return true;

		curandState* states = nullptr;
		cudaMalloc(&states, sizeof(curandState));
		kernels::SetUp<RealT><<<1, 1>>>(states, seed);
		kernels::RandShuffle<RealT><<<1, 1>>>(data, states, count);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool RandShufflePair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t count, const unsigned seed) noexcept
	{
		LA_ASSUME(data1 != nullptr);
		LA_ASSUME(data2 != nullptr);
		LA_ASSUME(count > 0);
		if (count <= 1)
			return true;

		curandState* states = nullptr;
		cudaMalloc(&states, sizeof(curandState));
		kernels::SetUp<RealT><<<1, 1>>>(states, seed);
		kernels::RandShufflePair<RealT><<<1, 1>>>(data1, data2, states, count);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool RandShuffleColumns(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld, const unsigned seed) noexcept
	{
		LA_ASSUME(data != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		if (nCols <= 1)
			return true;

		curandState* states = nullptr;
		cudaMalloc(&states, sizeof(curandState));
		kernels::SetUp<RealT><<<1, 1>>>(states, seed);

		static constexpr auto nThreadsPerBlock = 64;
		kernels::RandShuffleColumns<RealT><<<1, nThreadsPerBlock>>>(data, states, nRows, nCols, ld);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool RandShuffleColumnsPair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t nRows1, const std::size_t nRows2,
											  const std::size_t nCols, const std::size_t ld1, const std::size_t ld2, const unsigned seed) noexcept
	{
		LA_ASSUME(data1 != nullptr);
		LA_ASSUME(data2 != nullptr);
		LA_ASSUME(nRows1 > 0);
		LA_ASSUME(nRows2 > 0);
		LA_ASSUME(nCols > 0);
		if (nCols <= 1)
			return true;

		curandState* states = nullptr;
		cudaMalloc(&states, sizeof(curandState));
		kernels::SetUp<RealT><<<1, 1>>>(states, seed);

		static constexpr auto nThreadsPerBlock = 64;
		kernels::RandShuffleColumnsPair<RealT><<<1, nThreadsPerBlock>>>(data1, data2, states, nRows1, ld1, nRows2, ld2, nCols);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	// explicit template instantiations
	template bool RandUniform(float* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandUniform(double* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandUniform(int* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandUniform(unsigned char* const __restrict, const std::size_t, const unsigned) noexcept;

	template bool RandNormal(float* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandNormal(double* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandNormal(int* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandNormal(unsigned char* const __restrict, const std::size_t, const unsigned) noexcept;

	template bool RandShuffle(float* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandShuffle(double* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandShuffle(int* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandShuffle(unsigned char* const __restrict, const std::size_t, const unsigned) noexcept;

	template bool RandShufflePair(float* const __restrict, float* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandShufflePair(double* const __restrict, double* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandShufflePair(int* const __restrict, int* const __restrict, const std::size_t, const unsigned) noexcept;
	template bool RandShufflePair(unsigned char* const __restrict, unsigned char* const __restrict, const std::size_t, const unsigned) noexcept;

	template bool RandShuffleColumns(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const unsigned) noexcept;
	template bool RandShuffleColumns(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const unsigned) noexcept;
	template bool RandShuffleColumns(int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const unsigned) noexcept;
	template bool RandShuffleColumns(unsigned char* const __restrict, const std::size_t, const std::size_t, const std::size_t, const unsigned) noexcept;

	template bool RandShuffleColumnsPair(float* const __restrict, float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										 const std::size_t, const unsigned) noexcept;
	template bool RandShuffleColumnsPair(double* const __restrict, double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										 const std::size_t, const unsigned) noexcept;
	template bool RandShuffleColumnsPair(int* const __restrict, int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										 const std::size_t, const unsigned) noexcept;
	template bool RandShuffleColumnsPair(unsigned char* const __restrict, unsigned char* const __restrict, const std::size_t, const std::size_t, const std::size_t,
										 const std::size_t, const std::size_t, const unsigned) noexcept;
}	 // namespace la::routines::cuda
