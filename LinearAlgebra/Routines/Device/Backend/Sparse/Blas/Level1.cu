#include "Level1.h"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <cstdint>

namespace la::routines::cuda
{
	namespace
	{
		template<typename RealT>
		__global__ void SparseAddEqualKernel(RealT* const __restrict z, const RealT* const __restrict xValues, const int* const __restrict xIndices,
											 const std::size_t nnz, const RealT alpha)
		{
			const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (idx < nnz)
				z[xIndices[idx]] += alpha * xValues[idx];
		}
	}

	template<typename RealT>
	[[nodiscard]] bool SparseAddEqual(RealT* const __restrict z, const RealT* const __restrict xValues, const int* const __restrict xIndices,
									  const std::size_t nnz, const RealT alpha) noexcept
	{
		LA_ASSUME(z != nullptr);
		LA_ASSUME(xValues != nullptr);
		LA_ASSUME(xIndices != nullptr);
		LA_ASSUME(nnz > 0);

		constexpr std::size_t blockSize = 256;
		const std::size_t gridSize = (nnz + blockSize - 1) / blockSize;
		SparseAddEqualKernel<<<static_cast<unsigned int>(gridSize), static_cast<unsigned int>(blockSize)>>>(z, xValues, xIndices, nnz, alpha);

		device::cuda::Synchronize();
		return device::cuda::CheckForErrors();
	}

	template bool SparseAddEqual(float* const __restrict, const float* const __restrict, const int* const __restrict, const std::size_t, const float) noexcept;
	template bool SparseAddEqual(double* const __restrict, const double* const __restrict, const int* const __restrict, const std::size_t,
								 const double) noexcept;
}	 // namespace la::routines::cuda
