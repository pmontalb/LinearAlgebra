#include "Level2.h"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <algorithm>

namespace la::routines::cuda
{
	namespace kernels
	{
		// y = alpha * T * x + beta * y
		template<typename T, unsigned int BlockSize = 256>
		__global__ void Dot(T* __restrict__ y, const T* __restrict__ l, const T* __restrict__ d, const T* __restrict__ u, const T* __restrict__ x, const std::size_t size,
							const T alpha, const T beta)
		{
			__shared__ T sX[BlockSize + 2];
			const std::size_t tx = threadIdx.x;
			const std::size_t step = static_cast<std::size_t>(gridDim.x) * BlockSize;

			for (std::size_t base = static_cast<std::size_t>(blockIdx.x) * BlockSize; base < size; base += step)
			{
				const std::size_t i = base + tx;
				if (i < size)
					sX[tx + 1] = x[i];
				if (tx == 0 && base > 0)
					sX[0] = x[base - 1];
				if (tx == BlockSize - 1 && base + BlockSize < size)
					sX[BlockSize + 1] = x[base + BlockSize];

				__syncthreads();

				if (i < size)
				{
					T val = d[i] * sX[tx + 1];
					if (i > 0)
						val += l[i] * sX[tx];
					if (i + 1 < size)
						val += u[i] * sX[tx + 2];
					y[i] = alpha * val + beta * y[i];
				}

				__syncthreads();
			}
		}
	}	 // namespace kernels

	template<typename RealT>
	[[nodiscard]] bool TridiagonalDot(RealT* const __restrict y, const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
									  const RealT* const __restrict x, const std::size_t n, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(y != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(n >= 3);

		static constexpr unsigned int blockSize = 256;
		const auto nBlocks = static_cast<unsigned int>(std::min<std::size_t>((n + blockSize - 1) / blockSize, 4096));
		if (opA == MatrixOperation::None)
			kernels::Dot<RealT, blockSize><<<nBlocks, blockSize>>>(y, lower, diag, upper, x, n, alpha, beta);
		else
			kernels::Dot<RealT, blockSize><<<nBlocks, blockSize>>>(y, upper - 1, diag, lower + 1, x, n, alpha, beta);

		return device::cuda::CheckForErrors();
	}

	template bool TridiagonalDot(float* const __restrict, const float* const __restrict, const float* const __restrict, const float* const __restrict,
								 const float* const __restrict, const std::size_t, const MatrixOperation, const float, const float) noexcept;
	template bool TridiagonalDot(double* const __restrict, const double* const __restrict, const double* const __restrict, const double* const __restrict,
								 const double* const __restrict, const std::size_t, const MatrixOperation, const double, const double) noexcept;
}	 // namespace la::routines::cuda
