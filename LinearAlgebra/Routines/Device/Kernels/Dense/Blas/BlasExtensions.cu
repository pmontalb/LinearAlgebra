#include "BlasExtensions.h"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace la::routines::cuda
{
	namespace kernels
	{
		template<typename T, bool UnitAlpha>
		__global__ void HadamardProductKernel(T* const __restrict__ z, const T* const __restrict__ x, const T* const __restrict__ y, const std::size_t size, const T alpha)
		{
			const auto tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

			for (auto i = tid; i < size; i += step)
			{
				if constexpr (UnitAlpha)
					z[i] = x[i] * y[i];
				else
					z[i] = x[i] * y[i] * alpha;
			}
		}

		template<bool UnitAlpha>
		__global__ void HadamardProductDouble2Kernel(double* const __restrict__ z, const double* const __restrict__ x, const double* const __restrict__ y, const std::size_t size,
													 const double alpha)
		{
			const std::size_t vecCount = size / 2;
			const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

			auto* const __restrict__ z2 = reinterpret_cast<double2*>(z);
			const auto* const __restrict__ x2 = reinterpret_cast<const double2*>(x);
			const auto* const __restrict__ y2 = reinterpret_cast<const double2*>(y);

			for (std::size_t i = tid; i < vecCount; i += step)
			{
				const double2 xv = x2[i];
				const double2 yv = y2[i];
				if constexpr (UnitAlpha)
					z2[i] = make_double2(xv.x * yv.x, xv.y * yv.y);
				else
					z2[i] = make_double2(xv.x * yv.x * alpha, xv.y * yv.y * alpha);
			}

			if (tid == 0 && (size & 1U) != 0)
			{
				const std::size_t last = size - 1;
				if constexpr (UnitAlpha)
					z[last] = x[last] * y[last];
				else
					z[last] = x[last] * y[last] * alpha;
			}
		}

		template<bool UnitAlpha>
		__global__ void HadamardProductFloat4Kernel(float* const __restrict__ z, const float* const __restrict__ x, const float* const __restrict__ y, const std::size_t size,
													const float alpha)
		{
			const std::size_t vecCount = size / 4;
			const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

			auto* const __restrict__ z4 = reinterpret_cast<float4*>(z);
			const auto* const __restrict__ x4 = reinterpret_cast<const float4*>(x);
			const auto* const __restrict__ y4 = reinterpret_cast<const float4*>(y);

			for (std::size_t i = tid; i < vecCount; i += step)
			{
				const float4 xv = x4[i];
				const float4 yv = y4[i];
				if constexpr (UnitAlpha)
					z4[i] = make_float4(xv.x * yv.x, xv.y * yv.y, xv.z * yv.z, xv.w * yv.w);
				else
					z4[i] = make_float4(xv.x * yv.x * alpha, xv.y * yv.y * alpha, xv.z * yv.z * alpha, xv.w * yv.w * alpha);
			}

			const std::size_t tailStart = vecCount * 4;
			if (tid < size - tailStart)
			{
				const std::size_t idx = tailStart + tid;
				if constexpr (UnitAlpha)
					z[idx] = x[idx] * y[idx];
				else
					z[idx] = x[idx] * y[idx] * alpha;
			}
		}

		template<typename T, bool Add>
		__global__ void HadamardProductStridedKernel(T* const __restrict__ z, const T* const __restrict__ x, const T* const __restrict__ y, const std::size_t size,
													 const std::size_t strideZ, const std::size_t strideX, const std::size_t strideY)
		{
			const auto tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

			for (auto i = tid; i < size; i += step)
			{
				if constexpr (Add)
					z[i * strideZ] += x[i * strideX] * y[i * strideY];
				else
					z[i * strideZ] = x[i * strideX] * y[i * strideY];
			}
		}

		template<typename T, bool UnitAlpha>
		__global__ void HadamardProductInPlaceKernel(T* const __restrict__ z, const T* const __restrict__ x, const std::size_t size, const T alpha)
		{
			const auto tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

			for (auto i = tid; i < size; i += step)
			{
				if constexpr (UnitAlpha)
					z[i] *= x[i];
				else
					z[i] *= x[i] * alpha;
			}
		}

		template<bool UnitAlpha>
		__global__ void HadamardProductInPlaceDouble2Kernel(double* const __restrict__ z, const double* const __restrict__ x, const std::size_t size, const double alpha)
		{
			const std::size_t vecCount = size / 2;
			const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

			auto* const __restrict__ z2 = reinterpret_cast<double2*>(z);
			const auto* const __restrict__ x2 = reinterpret_cast<const double2*>(x);

			for (std::size_t i = tid; i < vecCount; i += step)
			{
				const double2 zv = z2[i];
				const double2 xv = x2[i];
				if constexpr (UnitAlpha)
					z2[i] = make_double2(zv.x * xv.x, zv.y * xv.y);
				else
					z2[i] = make_double2(zv.x * xv.x * alpha, zv.y * xv.y * alpha);
			}

			if (tid == 0 && (size & 1U) != 0)
			{
				const std::size_t last = size - 1;
				if constexpr (UnitAlpha)
					z[last] *= x[last];
				else
					z[last] *= x[last] * alpha;
			}
		}

		template<bool UnitAlpha>
		__global__ void HadamardProductInPlaceFloat4Kernel(float* const __restrict__ z, const float* const __restrict__ x, const std::size_t size, const float alpha)
		{
			const std::size_t vecCount = size / 4;
			const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

			auto* const __restrict__ z4 = reinterpret_cast<float4*>(z);
			const auto* const __restrict__ x4 = reinterpret_cast<const float4*>(x);

			for (std::size_t i = tid; i < vecCount; i += step)
			{
				const float4 zv = z4[i];
				const float4 xv = x4[i];
				if constexpr (UnitAlpha)
					z4[i] = make_float4(zv.x * xv.x, zv.y * xv.y, zv.z * xv.z, zv.w * xv.w);
				else
					z4[i] = make_float4(zv.x * xv.x * alpha, zv.y * xv.y * alpha, zv.z * xv.z * alpha, zv.w * xv.w * alpha);
			}

			const std::size_t tailStart = vecCount * 4;
			if (tid < size - tailStart)
			{
				const std::size_t idx = tailStart + tid;
				if constexpr (UnitAlpha)
					z[idx] *= x[idx];
				else
					z[idx] *= x[idx] * alpha;
			}
		}

		template<typename T>
		__global__ void ScaleColumnsKernel(T* __restrict__ z, const T* __restrict__ alpha, const std::size_t nRows, const std::size_t nCols, const std::size_t ld)
		{
			const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t col = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const std::size_t stepRow = static_cast<std::size_t>(gridDim.x) * blockDim.x;
			const std::size_t stepCol = static_cast<std::size_t>(gridDim.y) * blockDim.y;

			for (std::size_t c = col; c < nCols; c += stepCol)
			{
				const T a = alpha[c];
				T* const colPtr = z + c * ld;
				for (std::size_t r = row; r < nRows; r += stepRow)
					colPtr[r] *= a;
			}
		}

		template<typename T, bool FindMin, unsigned int BlockSize = 256>
		__global__ void ColumnWiseArgAbsExtremumKernel(int* __restrict__ out, const T* __restrict__ A, const std::size_t nRows, const std::size_t nCols, const std::size_t ld)
		{
			__shared__ double sVal[BlockSize];
			__shared__ int sIdx[BlockSize];

			const std::size_t col = blockIdx.x;
			if (col >= nCols)
				return;

			const T* const colPtr = A + col * ld;
			const unsigned int tid = threadIdx.x;

			double bestVal = 0.0;
			int bestIdx = -1;
			for (std::size_t r = tid; r < nRows; r += BlockSize)
			{
				const double v = fabs(static_cast<double>(colPtr[r]));
				const int idx = static_cast<int>(r);
				if (bestIdx < 0 || (FindMin ? (v < bestVal || (v == bestVal && idx < bestIdx)) : (v > bestVal || (v == bestVal && idx < bestIdx))))
				{
					bestVal = v;
					bestIdx = idx;
				}
			}

			sVal[tid] = bestVal;
			sIdx[tid] = bestIdx;
			__syncthreads();

			for (unsigned int stride = BlockSize / 2; stride > 0; stride >>= 1)
			{
				if (tid < stride)
				{
					const int otherIdx = sIdx[tid + stride];
					if (otherIdx >= 0)
					{
						const double otherVal = sVal[tid + stride];
						const int curIdx = sIdx[tid];
						const double curVal = sVal[tid];
						if (curIdx < 0 || (FindMin ? (otherVal < curVal || (otherVal == curVal && otherIdx < curIdx)) : (otherVal > curVal || (otherVal == curVal && otherIdx < curIdx))))
						{
							sVal[tid] = otherVal;
							sIdx[tid] = otherIdx;
						}
					}
				}
				__syncthreads();
			}

			if (tid == 0)
				out[col] = sIdx[0] + 1;
		}

		template<typename T>
		__global__ void BatchedTransposedKroneckerProductKernel(T* __restrict__ out, const T* __restrict__ x, const T* __restrict__ y, const std::size_t nRows,
																const std::size_t nCols, const std::size_t nCubes, const std::size_t ldOut, const std::size_t ldX,
																const std::size_t ldY, const T alpha)
		{
			const std::size_t r = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t c = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const std::size_t k = static_cast<std::size_t>(blockIdx.z);
			if (r < nRows && c < nCols && k < nCubes)
			{
				const std::size_t sliceOffset = k * ldOut * nCols;
				out[sliceOffset + c * ldOut + r] += alpha * x[k * ldX + r] * y[k * ldY + c];
			}
		}
	}	 // namespace kernels

	template<typename RealT>
	[[nodiscard]] bool ScaleColumns(RealT* const __restrict z, const RealT* const __restrict alpha, const std::size_t nRows, const std::size_t nCols,
									const std::size_t ldZ) noexcept
	{
		LA_ASSUME(z != nullptr);
		LA_ASSUME(alpha != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);

		static constexpr unsigned int blockX = 32;
		static constexpr unsigned int blockY = 8;
		static constexpr dim3 blockDim(blockX, blockY);
		const dim3 gridDim(static_cast<unsigned int>(std::min<std::size_t>((nRows + blockX - 1) / blockX, 4096)),
						   static_cast<unsigned int>(std::min<std::size_t>((nCols + blockY - 1) / blockY, 4096)));
		kernels::ScaleColumnsKernel<RealT><<<gridDim, blockDim>>>(z, alpha, nRows, nCols, ldZ);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count,
									   const RealT alpha) noexcept
	{
		LA_ASSUME(z != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(count > 0);
		static constexpr unsigned int blockSize = 256;
		const bool unitAlpha = (alpha >= RealT { 1 }) && (alpha <= RealT { 1 });
		const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(z) | reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(y)) & 15U) == 0;

		if constexpr (std::is_same_v<RealT, double>)
		{
			if (aligned16)
			{
				const std::size_t workItems = std::max<std::size_t>(count / 2, 1);
				const unsigned int gridSize = static_cast<unsigned int>(std::min<std::size_t>((workItems + blockSize - 1) / blockSize, 65535));
				if (unitAlpha)
					kernels::HadamardProductDouble2Kernel<true><<<gridSize, blockSize>>>(z, x, y, count, alpha);
				else
					kernels::HadamardProductDouble2Kernel<false><<<gridSize, blockSize>>>(z, x, y, count, alpha);
				return device::cuda::CheckForErrors();
			}
		}
		else if constexpr (std::is_same_v<RealT, float>)
		{
			if (aligned16)
			{
				const std::size_t workItems = std::max<std::size_t>(count / 4, 1);
				const unsigned int gridSize = static_cast<unsigned int>(std::min<std::size_t>((workItems + blockSize - 1) / blockSize, 65535));
				if (unitAlpha)
					kernels::HadamardProductFloat4Kernel<true><<<gridSize, blockSize>>>(z, x, y, count, alpha);
				else
					kernels::HadamardProductFloat4Kernel<false><<<gridSize, blockSize>>>(z, x, y, count, alpha);
				return device::cuda::CheckForErrors();
			}
		}

		const unsigned int gridSize = static_cast<unsigned int>(std::min<std::size_t>((count + blockSize - 1) / blockSize, 65535));
		if (unitAlpha)
			kernels::HadamardProductKernel<RealT, true><<<gridSize, blockSize>>>(z, x, y, count, alpha);
		else
			kernels::HadamardProductKernel<RealT, false><<<gridSize, blockSize>>>(z, x, y, count, alpha);

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool HadamardProductStrided(RealT* const __restrict z, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count,
											  const std::size_t strideZ, const std::size_t strideX, const std::size_t strideY, const VectorOperation op) noexcept
	{
		LA_ASSUME(z != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(count > 0);
		if (op == VectorOperation::Set && strideZ == 1 && strideX == 1 && strideY == 1)
			return HadamardProduct(z, x, y, count, RealT { 1 });

		static constexpr auto blockSize = 256u;
		const auto gridSize = static_cast<unsigned int>(std::min<std::size_t>((count + blockSize - 1) / blockSize, 65535));
		if (op == VectorOperation::Add)
			kernels::HadamardProductStridedKernel<RealT, true><<<gridSize, blockSize>>>(z, x, y, count, strideZ, strideX, strideY);
		else
			kernels::HadamardProductStridedKernel<RealT, false><<<gridSize, blockSize>>>(z, x, y, count, strideZ, strideX, strideY);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool HadamardProduct(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const RealT alpha) noexcept
	{
		LA_ASSUME(z != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(count > 0);
		static constexpr unsigned int blockSize = 256;
		const bool unitAlpha = (alpha >= RealT { 1 }) && (alpha <= RealT { 1 });
		const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(z) | reinterpret_cast<std::uintptr_t>(x)) & 15U) == 0;

		if constexpr (std::is_same_v<RealT, double>)
		{
			if (aligned16)
			{
				const std::size_t workItems = std::max<std::size_t>(count / 2, 1);
				const unsigned int gridSize = static_cast<unsigned int>(std::min<std::size_t>((workItems + blockSize - 1) / blockSize, 65535));
				if (unitAlpha)
					kernels::HadamardProductInPlaceDouble2Kernel<true><<<gridSize, blockSize>>>(z, x, count, alpha);
				else
					kernels::HadamardProductInPlaceDouble2Kernel<false><<<gridSize, blockSize>>>(z, x, count, alpha);
				return device::cuda::CheckForErrors();
			}
		}
		else if constexpr (std::is_same_v<RealT, float>)
		{
			if (aligned16)
			{
				const std::size_t workItems = std::max<std::size_t>(count / 4, 1);
				const unsigned int gridSize = static_cast<unsigned int>(std::min<std::size_t>((workItems + blockSize - 1) / blockSize, 65535));
				if (unitAlpha)
					kernels::HadamardProductInPlaceFloat4Kernel<true><<<gridSize, blockSize>>>(z, x, count, alpha);
				else
					kernels::HadamardProductInPlaceFloat4Kernel<false><<<gridSize, blockSize>>>(z, x, count, alpha);
				return device::cuda::CheckForErrors();
			}
		}

		const unsigned int gridSize = static_cast<unsigned int>(std::min<std::size_t>((count + blockSize - 1) / blockSize, 65535));
		if (unitAlpha)
			kernels::HadamardProductInPlaceKernel<RealT, true><<<gridSize, blockSize>>>(z, x, count, alpha);
		else
			kernels::HadamardProductInPlaceKernel<RealT, false><<<gridSize, blockSize>>>(z, x, count, alpha);

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool BatchedTransposedKroneckerProduct(RealT* const __restrict T, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes,
														 const std::size_t ldT, const RealT* const __restrict x, const std::size_t ldX, const RealT* const __restrict y,
														 const std::size_t ldY, const RealT alpha) noexcept
	{
		LA_ASSUME(T != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_ASSUME(nCubes > 0);

		static constexpr unsigned int blockX = 32;
		static constexpr unsigned int blockY = 8;
		static constexpr dim3 blockDim(blockX, blockY, 1);
		const dim3 gridDim(static_cast<unsigned int>((nRows + blockX - 1) / blockX), static_cast<unsigned int>((nCols + blockY - 1) / blockY),
						   static_cast<unsigned int>(nCubes));
		kernels::BatchedTransposedKroneckerProductKernel<RealT><<<gridDim, blockDim>>>(T, x, y, nRows, nCols, nCubes, ldT, ldX, ldY, alpha);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool ColumnWiseArgAbsMin(int* const __restrict argMin, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
										   const std::size_t ldA) noexcept
	{
		LA_ASSUME(argMin != nullptr);
		LA_ASSUME(A != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);

		static constexpr unsigned int blockSize = 256;
		const unsigned int gridSize = static_cast<unsigned int>(nCols);
		kernels::ColumnWiseArgAbsExtremumKernel<RealT, true, blockSize><<<gridSize, blockSize>>>(argMin, A, nRows, nCols, ldA);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool ColumnWiseArgAbsMax(int* const __restrict argMax, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
										   const std::size_t ldA) noexcept
	{
		LA_ASSUME(argMax != nullptr);
		LA_ASSUME(A != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);

		static constexpr unsigned int blockSize = 256;
		const unsigned int gridSize = static_cast<unsigned int>(nCols);
		kernels::ColumnWiseArgAbsExtremumKernel<RealT, false, blockSize><<<gridSize, blockSize>>>(argMax, A, nRows, nCols, ldA);
		return device::cuda::CheckForErrors();
	}

	template bool ScaleColumns(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	template bool ScaleColumns(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	template bool ScaleColumns(int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	template bool ScaleColumns(unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;

	template bool HadamardProduct(float* const __restrict, const float* const __restrict, const float* const __restrict, const std::size_t, const float) noexcept;
	template bool HadamardProduct(double* const __restrict, const double* const __restrict, const double* const __restrict, const std::size_t, const double) noexcept;
	template bool HadamardProduct(int* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const int) noexcept;
	template bool HadamardProduct(unsigned char* const __restrict, const unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t,
								  const unsigned char) noexcept;

	template bool HadamardProductStrided(float* const __restrict, const float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t,
										 const std::size_t, const std::size_t, const VectorOperation) noexcept;
	template bool HadamardProductStrided(double* const __restrict, const double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t,
										 const std::size_t, const std::size_t, const VectorOperation) noexcept;
	template bool HadamardProductStrided(int* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t, const std::size_t,
										 const std::size_t, const VectorOperation) noexcept;
	template bool HadamardProductStrided(unsigned char* const __restrict, const unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t,
										 const std::size_t, const std::size_t, const std::size_t, const VectorOperation) noexcept;

	template bool HadamardProduct(float* const __restrict, const float* const __restrict, const std::size_t, const float) noexcept;
	template bool HadamardProduct(double* const __restrict, const double* const __restrict, const std::size_t, const double) noexcept;
	template bool HadamardProduct(int* const __restrict, const int* const __restrict, const std::size_t, const int) noexcept;
	template bool HadamardProduct(unsigned char* const __restrict, const unsigned char* const __restrict, const std::size_t, const unsigned char) noexcept;

	template bool BatchedTransposedKroneckerProduct(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
													const float* const __restrict, const std::size_t, const float* const __restrict, const std::size_t, const float) noexcept;
	template bool BatchedTransposedKroneckerProduct(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
													const double* const __restrict, const std::size_t, const double* const __restrict, const std::size_t, const double) noexcept;

	template bool ColumnWiseArgAbsMin(int* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	template bool ColumnWiseArgAbsMin(int* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;

	template bool ColumnWiseArgAbsMax(int* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
	template bool ColumnWiseArgAbsMax(int* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t) noexcept;
}	 // namespace la::routines::cuda
