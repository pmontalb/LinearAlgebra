#include "Level3.h"
#include "Routines/Device/Cuda/DeviceManager.cuh"

namespace la::routines::cuda
{
	namespace kernels
	{
		// y = alpha * T * x + beta * y
		template<typename T, unsigned int TileX = 32, unsigned int TileY = 8>
		__global__ void Multiply(T* __restrict__ y, const T* __restrict__ l, const T* __restrict__ d, const T* __restrict__ u, const T* __restrict__ x,
								 const std::size_t nRows, const std::size_t nCols, const std::size_t ldY, const std::size_t ldX, const T alpha, const T beta)
		{
			__shared__ T sX[TileY][TileX + 2];
			const std::size_t tx = threadIdx.x;
			const std::size_t ty = threadIdx.y;
			const std::size_t stepX = static_cast<std::size_t>(gridDim.x) * TileX;
			const std::size_t stepY = static_cast<std::size_t>(gridDim.y) * TileY;

			for (std::size_t baseY = static_cast<std::size_t>(blockIdx.y) * TileY; baseY < nCols; baseY += stepY)
			{
				const std::size_t j = baseY + ty;
				for (std::size_t baseX = static_cast<std::size_t>(blockIdx.x) * TileX; baseX < nRows; baseX += stepX)
				{
					const std::size_t i = baseX + tx;
					if (j < nCols)
					{
						if (i < nRows)
							sX[ty][tx + 1] = x[i + j * ldX];
						if (tx == 0 && baseX > 0)
							sX[ty][0] = x[(baseX - 1) + j * ldX];
						if (tx == TileX - 1 && baseX + TileX < nRows)
							sX[ty][TileX + 1] = x[(baseX + TileX) + j * ldX];
					}

					__syncthreads();

					if (i < nRows && j < nCols)
					{
						T val = d[i] * sX[ty][tx + 1];
						if (i > 0)
							val += l[i] * sX[ty][tx];
						if (i + 1 < nRows)
							val += u[i] * sX[ty][tx + 2];
						const std::size_t idx = i + j * ldY;
						y[idx] = alpha * val + beta * y[idx];
					}

					__syncthreads();
				}
			}
		}
	}	 // namespace kernels

	template<typename RealT>
	[[nodiscard]] bool TridiagonalMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict lower, const RealT* const __restrict diag,
										   const RealT* const __restrict upper, const RealT* const __restrict C, const std::size_t ldC, const std::size_t nRows,
										   const std::size_t nCols, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRows >= 3);
		LA_ASSUME(nCols > 0);

		static constexpr unsigned int tileX = 32;
		static constexpr unsigned int tileY = 8;
		static constexpr dim3 blockDim(tileX, tileY);
		const dim3 gridDim(static_cast<unsigned int>((nRows + tileX - 1) / tileX), static_cast<unsigned int>((nCols + tileY - 1) / tileY));

		if (opA == MatrixOperation::None)
			kernels::Multiply<RealT, tileX, tileY><<<gridDim, blockDim>>>(A, lower, diag, upper, C, nRows, nCols, ldA, ldC, alpha, beta);
		else
			kernels::Multiply<RealT, tileX, tileY><<<gridDim, blockDim>>>(A, upper - 1, diag, lower + 1, C, nRows, nCols, ldA, ldC, alpha, beta);

		return device::cuda::CheckForErrors();
	}

	template bool TridiagonalMultiply(float* const __restrict, const std::size_t, const float* const __restrict, const float* const __restrict, const float* const __restrict,
									  const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const float,
									  const float) noexcept;
	template bool TridiagonalMultiply(double* const __restrict, const std::size_t, const double* const __restrict, const double* const __restrict, const double* const __restrict,
									  const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const double,
									  const double) noexcept;
}	 // namespace la::routines::cuda
