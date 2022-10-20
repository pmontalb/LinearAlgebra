
#include "DeviceManager.cuh"
#include "DeviceTraits.cuh"
#include "Random.h"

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
		__global__ void RandUniform(T* ptr, curandState* state, const std::size_t size)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			// Copy state to local memory for efficiency
			auto localState = state[tid];

			constexpr auto one = static_cast<T>(1);
			for (auto i = tid; i < (size + 1ul) / 2ul; i += step)
			{
				if constexpr (std::is_same_v<T, double>)
					ptr[2 * i] = curand_uniform_double(&localState);
				else
					ptr[2 * i] = curand_uniform(&localState);

				// variance reduction
				if (2 * i + 1 < size)
					ptr[2 * i + 1] = one - ptr[2 * i];
			}

			// Copy state back to global memory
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
		__global__ void RandNormal(T* ptr, curandState* state, const std::size_t size)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			// Copy state to local memory for efficiency
			auto localState = state[tid];

			typename detail::Traits<T>::vectorizedType randOut;
			constexpr auto one = static_cast<T>(1);
			for (auto i = tid; i < (size + 3ul) / 4ul; i += step)
			{
				if constexpr (std::is_same_v<T, double>)
					randOut = curand_normal2_double(&localState);
				else
					randOut = curand_normal2(&localState);

				ptr[4 * i] = randOut.x;
				if (4 * i + 1 < size)
					ptr[4 * i + 1] = randOut.y;

				// variance reduction
				if (4 * i + 2 < size)
					ptr[4 * i + 2] = -ptr[4 * i];
				if (4 * i + 3 < size)
					ptr[4 * i + 3] = -ptr[4 * i + 1];
			}

			// Copy state back to global memory
			state[tid] = localState;
		}

		template<typename T>
		__device__ void Swap(T* ptr, const size_t i, const size_t j)
		{
			const T tmp = ptr[i];
			ptr[i] = ptr[j];
			ptr[j] = tmp;
		}

		template<typename T>
		__global__ void RandShuffle(T* ptr, curandState* state, const std::size_t size)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			// Copy state to local memory for efficiency
			auto localState = state[tid];

			for (auto i = tid; i < size; i += step)
			{
				// generate rand numbers from 0 to i
				const auto newIndex = curand(&localState) % (i + 1);
				Swap(ptr, i, newIndex);
			}

			// Copy state back to global memory
			state[tid] = localState;
		}

		template<typename T>
		__global__ void RandShufflePair(T* __restrict__ ptr1, T* __restrict__ ptr2, curandState* state, const std::size_t size)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			// Copy state to local memory for efficiency
			auto localState = state[tid];

			for (auto i = tid; i < size; i += step)
			{
				// generate rand numbers from 0 to i
				const auto newIndex = curand(&localState) % (i + 1);
				Swap(ptr1, i, newIndex);
				Swap(ptr2, i, newIndex);
			}

			// Copy state back to global memory
			state[tid] = localState;
		}

		template<typename T>
		__global__ void RandShuffleColumns(T* ptr, curandState* state, const std::size_t nRows, const std::size_t nCols)
		{
			const auto tidX = blockIdx.x * blockDim.x + threadIdx.x;
			const auto stepX = gridDim.x * blockDim.x;

			const auto tidY = blockIdx.y * blockDim.y + threadIdx.y;
			const auto stepY = gridDim.y * blockDim.y;

			// Copy state to local memory for efficiency
			auto localState = state[tidY];

			for (auto j = tidY; j < nCols; j += stepY)
			{
				// generate rand numbers from 0 to j
				const auto newIndex = curand(&localState) % (j + 1);
				const auto offset = j * nRows;
				const auto newOffset = newIndex * nRows;

				for (size_t i = tidX; i < nRows; i += stepX)
					Swap(ptr, i + offset, i + newOffset);
			}

			// Copy state back to global memory
			state[tidY] = localState;
		}

		template<typename T>
		__global__ void RandShuffleColumnsPair(T* __restrict__ ptr1, T* __restrict__ ptr2, curandState* state, const std::size_t nRows1, const std::size_t nRows2, const std::size_t nCols)
		{
			const auto tidX = blockIdx.x * blockDim.x + threadIdx.x;
			const auto stepX = gridDim.x * blockDim.x;

			const auto tidY = blockIdx.y * blockDim.y + threadIdx.y;
			const auto stepY = gridDim.y * blockDim.y;

			// Copy state to local memory for efficiency
			auto localState = state[tidY];

			for (size_t j = tidY; j < nCols; j += stepY)
			{
				// generate rand numbers from 0 to j
				const auto newIndex = curand(&localState) % (j + 1);

				size_t offset = j * nRows1;
				size_t newOffset = newIndex * nRows1;
				for (size_t i = tidX; i < nRows1; i += stepX)
					Swap(ptr1, i + offset, i + newOffset);

				offset = j * nRows2;
				newOffset = newIndex * nRows2;
				for (size_t i = tidX; i < nRows2; i += stepX)
					Swap(ptr2, i + offset, i + newOffset);
			}

			// Copy state back to global memory
			state[tidY] = localState;
		}
	}	 // namespace kernels

	namespace detail
	{
		inline void GetBestDimension(dim3& block, dim3& grid, const std::size_t nBlocks, const std::size_t problemDimension)
		{
			// Get device properties
			int device;
			cudaGetDevice(&device);

			cudaDeviceProp deviceProperties;
			cudaGetDeviceProperties(&deviceProperties, device);

			// Determine how to divide the work between cores
			block.x = nBlocks;
			grid.x = (problemDimension + nBlocks - 1) / nBlocks;

			// Aim to launch around ten or more times as many blocks as there
			// are multiprocessors on the target device.
			const unsigned blocksPerSM = 10;
			const int& numSMs = deviceProperties.multiProcessorCount;

			while (grid.x > 2 * blocksPerSM * numSMs)
				grid.x >>= 1;
		}
	}	 // namespace detail

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandUniform(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static constexpr auto nBlocks = 64;
		dim3 block;
		dim3 grid;
		detail::GetBestDimension(block, grid, nBlocks, buffer.size);

		curandState* states = nullptr;
		cudaMalloc(&states, grid.x * block.x * sizeof(curandState));
		kernels::SetUp<typename DomainTraits<DomainT>::Type><<<grid, block>>>(states, seed);

		kernels::RandUniform<typename DomainTraits<DomainT>::Type><<<grid, block, block.x * sizeof(unsigned int)>>>(buffer.GetPointer(), states, buffer.size);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandNormal(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static constexpr auto nBlocks = 64;
		dim3 block;
		dim3 grid;
		detail::GetBestDimension(block, grid, nBlocks, buffer.size);

		curandState* states = nullptr;
		cudaMalloc(&states, grid.x * block.x * sizeof(curandState));
		kernels::SetUp<typename DomainTraits<DomainT>::Type><<<grid, block>>>(states, seed);

		kernels::RandNormal<typename DomainTraits<DomainT>::Type><<<grid, block, block.x * sizeof(unsigned int)>>>(buffer.GetPointer(), states, buffer.size);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandShuffle(buffer::MemoryBuffer<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static constexpr auto nBlocks = 64;
		dim3 block;
		dim3 grid;
		detail::GetBestDimension(block, grid, nBlocks, buffer.size);

		curandState* states = nullptr;
		cudaMalloc(&states, grid.x * block.x * sizeof(curandState));
		kernels::SetUp<typename DomainTraits<DomainT>::Type><<<grid, block>>>(states, seed);

		// TODO: vectorize it
		kernels::RandShuffle<typename DomainTraits<DomainT>::Type><<<1, 1, 1>>>(buffer.GetPointer(), states, buffer.size);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandShufflePair(buffer::MemoryBuffer<ProviderT, DomainT>& buffer1, buffer::MemoryBuffer<ProviderT, DomainT>& buffer2, const unsigned seed)
	{
		static constexpr auto nBlocks = 64;
		dim3 block;
		dim3 grid;
		detail::GetBestDimension(block, grid, nBlocks, buffer1.size);

		curandState* states = nullptr;
		cudaMalloc(&states, grid.x * block.x * sizeof(curandState));
		kernels::SetUp<typename DomainTraits<DomainT>::Type><<<grid, block>>>(states, seed);

		// TODO: vectorize it
		kernels::RandShufflePair<typename DomainTraits<DomainT>::Type><<<1, 1, 1>>>(buffer1.GetPointer(), buffer2.GetPointer(), states, buffer1.size);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandShuffleColumns(buffer::MemoryTile<ProviderT, DomainT>& buffer, const unsigned seed) noexcept
	{
		static constexpr auto nBlocks = 64;
		dim3 block;
		dim3 grid;
		detail::GetBestDimension(block, grid, nBlocks, buffer.nCols);

		curandState* states = nullptr;
		cudaMalloc(&states, grid.x * block.x * sizeof(curandState));
		kernels::SetUp<typename DomainTraits<DomainT>::Type><<<grid, block>>>(states, seed);

		static constexpr auto nThreadsPerBlock = 64;

		// parallelized on rows
		kernels::RandShuffleColumns<typename DomainTraits<DomainT>::Type><<<nBlocks, nThreadsPerBlock>>>(buffer.GetPointer(), states, buffer.nRows, buffer.nCols);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] bool RandShuffleColumnsPair(buffer::MemoryTile<ProviderT, DomainT>& buffer1, buffer::MemoryTile<ProviderT, DomainT>& buffer2, const unsigned seed)
	{
		static constexpr auto nBlocks = 64;
		dim3 block;
		dim3 grid;
		detail::GetBestDimension(block, grid, nBlocks, buffer1.nCols);

		curandState* states = nullptr;
		cudaMalloc(&states, grid.x * block.x * sizeof(curandState));
		kernels::SetUp<typename DomainTraits<DomainT>::Type><<<grid, block>>>(states, seed);

		static constexpr auto nThreadsPerBlock = 64;

		// parallelized on rows
		kernels::RandShuffleColumnsPair<typename DomainTraits<DomainT>::Type><<<nBlocks, nThreadsPerBlock>>>(buffer1.GetPointer(), buffer2.GetPointer(), states, buffer1.nRows, buffer2.nRows, buffer1.nCols);

		cudaFree(states);
		return device::cuda::CheckForErrors();
	}

	// explicit template instantiations
	REGISTER_TEMPLATE(, RandUniform, MemoryBuffer, COMMA const unsigned);
	REGISTER_TEMPLATE(, RandNormal, MemoryBuffer, COMMA const unsigned);
	REGISTER_TEMPLATE(, RandShuffle, MemoryBuffer, COMMA const unsigned);
	REGISTER_TEMPLATE_2(, RandShufflePair, MemoryBuffer, MemoryBuffer, COMMA const unsigned);
	REGISTER_TEMPLATE(, RandShuffleColumns, MemoryTile, COMMA const unsigned);
	REGISTER_TEMPLATE_2(, RandShuffleColumnsPair, MemoryTile, MemoryTile, COMMA const unsigned);

}	 // namespace la::routines::cuda
