#include "TridiagonalSolver.h"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <algorithm>

namespace la::routines::cuda
{
	namespace kernels
	{
		// each thread does one column
		template<typename T>
		__global__ void ThomasAlgorithm(T* __restrict__ out, const T* __restrict__ lowerDiag_, const T* __restrict__ diag_, const T* __restrict__ upperDiag_,
										const T* __restrict__ rhs, T* __restrict__ workBuffer, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
										const std::size_t ldRhs)
		{
			static constexpr auto one = T(1);

			if (threadIdx.x == 0)
			{
				const auto diagInverse = one / diag_[0];
				workBuffer[0] = upperDiag_[0] * diagInverse;
				for (std::size_t i = 1; i < nRows; ++i)
				{
					const auto m = one / (diag_[i] - lowerDiag_[i] * workBuffer[i - 1]);
					workBuffer[i] = upperDiag_[i] * m;
				}
			}
			__syncthreads();

			const auto diagInverse = one / diag_[0];
			for (std::size_t j = threadIdx.x; j < nCols; j += blockDim.x)
			{
				out[0 + j * ldOut] = rhs[0 + j * ldRhs] * diagInverse;

				// forward substitution
				for (std::size_t i = 1; i < nRows; ++i)
				{
					const auto m = one / (diag_[i] - lowerDiag_[i] * workBuffer[i - 1]);
					out[i + j * ldOut] = (rhs[i + j * ldRhs] - lowerDiag_[i] * out[i - 1 + j * ldOut]) * m;
				}

				// backward substitution
				for (std::size_t iIter = nRows - 1; iIter != 0; --iIter)
				{
					const auto i = iIter - 1;
					out[i + j * ldOut] -= workBuffer[i] * out[iIter + j * ldOut];
				}
			}
		}
	}	 // namespace kernels

	template<typename RealT>
	[[nodiscard]] bool ThomasAlgorithm(RealT* const __restrict out, const std::size_t ldOut, const RealT* const __restrict lower, const RealT* const __restrict diag,
									   const RealT* const __restrict upper, const RealT* const __restrict rhs, const std::size_t ldRhs, RealT* const __restrict workBuffer,
									   const std::size_t nRows, const std::size_t nCols, const MatrixOperation opB) noexcept
	{
		LA_ASSUME(out != nullptr && lower != nullptr && diag != nullptr && upper != nullptr && rhs != nullptr && workBuffer != nullptr && nRows >= 3 && nCols > 0);

		const auto nThreads = static_cast<unsigned int>(std::min<std::size_t>(std::max<std::size_t>(nCols, 1), 256));
		if (opB == MatrixOperation::None)
			kernels::ThomasAlgorithm<<<1, nThreads>>>(out, lower, diag, upper, rhs, workBuffer, nRows, nCols, ldOut, ldRhs);
		else
			kernels::ThomasAlgorithm<<<1, nThreads>>>(out, upper - 1, diag, lower + 1, rhs, workBuffer, nRows, nCols, ldOut, ldRhs);

		return device::cuda::CheckForErrors();
	}

	template bool ThomasAlgorithm(float* const __restrict, const std::size_t, const float* const __restrict, const float* const __restrict, const float* const __restrict,
								  const float* const __restrict, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
								  const MatrixOperation) noexcept;
	template bool ThomasAlgorithm(double* const __restrict, const std::size_t, const double* const __restrict, const double* const __restrict, const double* const __restrict,
								  const double* const __restrict, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
								  const MatrixOperation) noexcept;
}	 // namespace la::routines::cuda
