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

		template<typename T>
		__global__ void CyclicShermanMorrisonSetup(T* const __restrict__ diag, T* const __restrict__ u, T* const __restrict__ deviceScalars, const std::size_t nRows,
												   const T bottomLeft, const T topRight)
		{
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				const T d0 = diag[0];
				const T gamma = (d0 != T(0)) ? -d0 : T(1);
				const T betaOverGamma = topRight / gamma;
				diag[0] = d0 - gamma;
				diag[nRows - 1] -= bottomLeft * betaOverGamma;
				u[0] = gamma;
				u[nRows - 1] = bottomLeft;
				deviceScalars[0] = betaOverGamma;
			}
		}

		template<typename T>
		__global__ void CyclicShermanMorrisonFinalize(T* const __restrict__ deviceScalars, const T* const __restrict__ z, const std::size_t nRows)
		{
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				const T betaOverGamma = deviceScalars[0];
				const T denom = T(1) + z[0] + betaOverGamma * z[nRows - 1];
				deviceScalars[1] = T(1) / denom;
			}
		}

		template<typename T>
		__global__ void CyclicShermanMorrisonUpdate(T* const __restrict__ X, const T* const __restrict__ z, const T* const __restrict__ deviceScalars, const std::size_t nRows,
													const std::size_t nCols, const std::size_t ldX)
		{
			const std::size_t col = blockIdx.y;
			if (col >= nCols)
				return;

			const T betaOverGamma = deviceScalars[0];
			const T invDenom = deviceScalars[1];
			T* const __restrict__ colPtr = X + col * ldX;
			const T factor = (colPtr[0] + betaOverGamma * colPtr[nRows - 1]) * invDenom;

			const std::size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
			const std::size_t step = gridDim.x * blockDim.x;
			for (std::size_t i = tid; i < nRows; i += step)
				colPtr[i] -= factor * z[i];
		}
	}	 // namespace kernels

	template<typename RealT>
	[[nodiscard]] bool ThomasAlgorithm(RealT* const __restrict out, const std::size_t ldOut, const RealT* const __restrict lower, const RealT* const __restrict diag,
									   const RealT* const __restrict upper, const RealT* const __restrict rhs, const std::size_t ldRhs, RealT* const __restrict workBuffer,
									   const std::size_t nRows, const std::size_t nCols, const MatrixOperation opB) noexcept
	{
		LA_ASSUME(out != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(rhs != nullptr);
		LA_ASSUME(workBuffer != nullptr);
		LA_ASSUME(nRows >= 3);
		LA_ASSUME(nCols > 0);

		const auto nThreads = static_cast<unsigned int>(std::min<std::size_t>(std::max<std::size_t>(nCols, 1), 256));
		if (opB == MatrixOperation::None)
			kernels::ThomasAlgorithm<<<1, nThreads>>>(out, lower, diag, upper, rhs, workBuffer, nRows, nCols, ldOut, ldRhs);
		else
			kernels::ThomasAlgorithm<<<1, nThreads>>>(out, upper - 1, diag, lower + 1, rhs, workBuffer, nRows, nCols, ldOut, ldRhs);

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool CyclicShermanMorrisonSetup(RealT* const __restrict diag, RealT* const __restrict u, RealT* const __restrict deviceScalars, const std::size_t nRows,
												  const RealT bottomLeft, const RealT topRight) noexcept
	{
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(u != nullptr);
		LA_ASSUME(deviceScalars != nullptr);
		LA_ASSUME(nRows >= 2);
		kernels::CyclicShermanMorrisonSetup<<<1, 1>>>(diag, u, deviceScalars, nRows, bottomLeft, topRight);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool CyclicShermanMorrisonFinalize(RealT* const __restrict deviceScalars, const RealT* const __restrict z, const std::size_t nRows) noexcept
	{
		LA_ASSUME(deviceScalars != nullptr);
		LA_ASSUME(z != nullptr);
		LA_ASSUME(nRows >= 2);
		kernels::CyclicShermanMorrisonFinalize<<<1, 1>>>(deviceScalars, z, nRows);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool CyclicShermanMorrisonUpdate(RealT* const __restrict X, const RealT* const __restrict z, const RealT* const __restrict deviceScalars,
												   const std::size_t nRows, const std::size_t nCols, const std::size_t ldX) noexcept
	{
		LA_ASSUME(X != nullptr);
		LA_ASSUME(z != nullptr);
		LA_ASSUME(deviceScalars != nullptr);
		LA_ASSUME(nRows >= 2);
		LA_ASSUME(nCols >= 1);
		static constexpr unsigned int blockSize = 256;
		const auto gridX = static_cast<unsigned int>(std::min<std::size_t>((nRows + blockSize - 1) / blockSize, 4096));
		const dim3 grid(gridX, static_cast<unsigned int>(nCols), 1);
		kernels::CyclicShermanMorrisonUpdate<<<grid, blockSize>>>(X, z, deviceScalars, nRows, nCols, ldX);
		return device::cuda::CheckForErrors();
	}

	template bool ThomasAlgorithm(float* const __restrict, const std::size_t, const float* const __restrict, const float* const __restrict, const float* const __restrict,
								  const float* const __restrict, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
								  const MatrixOperation) noexcept;
	template bool ThomasAlgorithm(double* const __restrict, const std::size_t, const double* const __restrict, const double* const __restrict, const double* const __restrict,
								  const double* const __restrict, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
								  const MatrixOperation) noexcept;

	template bool CyclicShermanMorrisonSetup(float* const __restrict, float* const __restrict, float* const __restrict, const std::size_t, const float, const float) noexcept;
	template bool CyclicShermanMorrisonSetup(double* const __restrict, double* const __restrict, double* const __restrict, const std::size_t, const double, const double) noexcept;

	template bool CyclicShermanMorrisonFinalize(float* const __restrict, const float* const __restrict, const std::size_t) noexcept;
	template bool CyclicShermanMorrisonFinalize(double* const __restrict, const double* const __restrict, const std::size_t) noexcept;

	template bool CyclicShermanMorrisonUpdate(float* const __restrict, const float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t,
											  const std::size_t) noexcept;
	template bool CyclicShermanMorrisonUpdate(double* const __restrict, const double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t,
											  const std::size_t) noexcept;
}	 // namespace la::routines::cuda
