#include "Level1.h"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <algorithm>
#include <cstdint>

namespace la::routines::cuda
{
	namespace kernels
	{
		template<typename T>
		struct Vec4Traits
		{
			using Vec = T;
			static constexpr std::size_t width = 1;
		};

		template<>
		struct Vec4Traits<float>
		{
			using Vec = float4;
			static constexpr std::size_t width = 4;
		};

		template<>
		struct Vec4Traits<double>
		{
			using Vec = double2;
			static constexpr std::size_t width = 2;
		};

		template<>
		struct Vec4Traits<int>
		{
			using Vec = int4;
			static constexpr std::size_t width = 4;
		};

		template<typename T>
		__global__ void VectorAddEqual(T* __restrict__ z, const T* __restrict__ x, const std::size_t size, const T alpha)
		{
			const auto tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

			using Vec = typename Vec4Traits<T>::Vec;
			constexpr std::size_t width = Vec4Traits<T>::width;
			if constexpr (width > 1)
			{
				const bool aligned = ((reinterpret_cast<std::uintptr_t>(z) | reinterpret_cast<std::uintptr_t>(x)) & 15u) == 0;
				if (aligned)
				{
					const std::size_t vecCount = size / width;
					auto* __restrict__ zVec = reinterpret_cast<Vec*>(z);
					const auto* __restrict__ xVec = reinterpret_cast<const Vec*>(x);
					for (std::size_t i = tid; i < vecCount; i += step)
					{
						const Vec vx = xVec[i];
						Vec vz = zVec[i];
						vz.x += alpha * vx.x;
						vz.y += alpha * vx.y;
						if constexpr (width == 4)
						{
							vz.z += alpha * vx.z;
							vz.w += alpha * vx.w;
						}
						zVec[i] = vz;
					}
					for (std::size_t i = vecCount * width + tid; i < size; i += step)
						z[i] += alpha * x[i];
					return;
				}
			}
			for (std::size_t i = tid; i < size; i += step)
				z[i] += alpha * x[i];
		}

		template<typename T>
		__global__ void VectorScale(T* __restrict__ z, const std::size_t size, const T alpha)
		{
			const auto tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

			using Vec = typename Vec4Traits<T>::Vec;
			constexpr std::size_t width = Vec4Traits<T>::width;
			if constexpr (width > 1)
			{
				const bool aligned = (reinterpret_cast<std::uintptr_t>(z) & 15u) == 0;
				if (aligned)
				{
					const std::size_t vecCount = size / width;
					auto* __restrict__ zVec = reinterpret_cast<Vec*>(z);
					for (std::size_t i = tid; i < vecCount; i += step)
					{
						Vec vz = zVec[i];
						vz.x *= alpha;
						vz.y *= alpha;
						if constexpr (width == 4)
						{
							vz.z *= alpha;
							vz.w *= alpha;
						}
						zVec[i] = vz;
					}
					for (std::size_t i = vecCount * width + tid; i < size; i += step)
						z[i] *= alpha;
					return;
				}
			}
			for (std::size_t i = tid; i < size; i += step)
				z[i] *= alpha;
		}

		template<typename T>
		__global__ void VectorAddEqualStrided(T* __restrict__ z, const T* __restrict__ x, const std::size_t size, const std::size_t strideZ, const std::size_t strideX,
											  const T alpha)
		{
			const auto tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
			for (std::size_t i = tid; i < size; i += step)
				z[i * strideZ] += alpha * x[i * strideX];
		}

		template<typename T>
		__global__ void VectorScaleStrided(T* __restrict__ z, const std::size_t size, const std::size_t strideZ, const T alpha)
		{
			const auto tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
			for (std::size_t i = tid; i < size; i += step)
				z[i * strideZ] *= alpha;
		}
	}	 // namespace kernels

	namespace kernel
	{
		template<typename RealT>
		[[nodiscard]] bool AddEqual(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const std::size_t strideZ, const std::size_t strideX,
									const RealT alpha) noexcept
		{
			LA_ASSUME(z != nullptr);
			LA_ASSUME(x != nullptr);
			LA_ASSUME(count > 0);

			static constexpr std::size_t blockSize = 256;
			const auto nBlocks = static_cast<unsigned int>(std::min<std::size_t>((count + blockSize - 1) / blockSize, 4096));
			if (strideZ == 1 && strideX == 1)
				kernels::VectorAddEqual<<<nBlocks, static_cast<unsigned int>(blockSize)>>>(z, x, count, alpha);
			else
				kernels::VectorAddEqualStrided<<<nBlocks, static_cast<unsigned int>(blockSize)>>>(z, x, count, strideZ, strideX, alpha);

			return device::cuda::CheckForErrors();
		}

		template<typename RealT>
		[[nodiscard]] bool Scale(RealT* const __restrict z, const std::size_t count, const std::size_t strideZ, const RealT alpha) noexcept
		{
			LA_ASSUME(z != nullptr);
			LA_ASSUME(count > 0);

			static constexpr std::size_t blockSize = 256;
			const auto nBlocks = static_cast<unsigned int>(std::min<std::size_t>((count + blockSize - 1) / blockSize, 4096));
			if (strideZ == 1)
				kernels::VectorScale<<<nBlocks, static_cast<unsigned int>(blockSize)>>>(z, count, alpha);
			else
				kernels::VectorScaleStrided<<<nBlocks, static_cast<unsigned int>(blockSize)>>>(z, count, strideZ, alpha);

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
	}	 // namespace kernel
}	 // namespace la::routines::cuda
