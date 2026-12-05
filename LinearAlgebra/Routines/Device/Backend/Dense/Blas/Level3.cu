#include "Level3.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <type_traits>

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SubMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const RealT* const __restrict C,
								   const std::size_t ldC, const std::size_t m, const std::size_t kDim, const std::size_t n, const MatrixOperation opB, const MatrixOperation opC,
								   const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(m > 0);
		LA_ASSUME(n > 0);
		LA_ASSUME(kDim > 0);
		const auto& handle = detail::CublasHandle();

		if constexpr (std::is_same_v<RealT, float>)
			cublasSgemm(handle, cublasOperation[static_cast<unsigned>(opB)], cublasOperation[static_cast<unsigned>(opC)], static_cast<int>(m), static_cast<int>(n),
						static_cast<int>(kDim), &alpha, B, static_cast<int>(ldB), C, static_cast<int>(ldC), &beta, A, static_cast<int>(ldA));
		else if constexpr (std::is_same_v<RealT, double>)
			cublasDgemm(handle, cublasOperation[static_cast<unsigned>(opB)], cublasOperation[static_cast<unsigned>(opC)], static_cast<int>(m), static_cast<int>(n),
						static_cast<int>(kDim), &alpha, B, static_cast<int>(ldB), C, static_cast<int>(ldC), &beta, A, static_cast<int>(ldA));
		else
			StaticAssertFail<RealT>();

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool BatchedMultiply(RealT* const __restrict A, const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict B, const std::size_t ldB,
									   const std::size_t strideB, const RealT* const __restrict C, const std::size_t ldC, const std::size_t strideC, const std::size_t m,
									   const std::size_t n, const std::size_t kDim, const std::size_t nCubes, const MatrixOperation opB, const MatrixOperation opC,
									   const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(m > 0);
		LA_ASSUME(n > 0);
		LA_ASSUME(kDim > 0);
		LA_ASSUME(nCubes > 0);
		const auto& handle = detail::CublasHandle();

		if constexpr (std::is_same_v<RealT, float>)
			cublasSgemmStridedBatched(handle, cublasOperation[static_cast<unsigned>(opB)], cublasOperation[static_cast<unsigned>(opC)], static_cast<int>(m), static_cast<int>(n),
									  static_cast<int>(kDim), &alpha, B, static_cast<int>(ldB), static_cast<long long>(strideB), C, static_cast<int>(ldC),
									  static_cast<long long>(strideC), &beta, A, static_cast<int>(ldA), static_cast<long long>(strideA), static_cast<int>(nCubes));
		else if constexpr (std::is_same_v<RealT, double>)
			cublasDgemmStridedBatched(handle, cublasOperation[static_cast<unsigned>(opB)], cublasOperation[static_cast<unsigned>(opC)], static_cast<int>(m), static_cast<int>(n),
									  static_cast<int>(kDim), &alpha, B, static_cast<int>(ldB), static_cast<long long>(strideB), C, static_cast<int>(ldC),
									  static_cast<long long>(strideC), &beta, A, static_cast<int>(ldA), static_cast<long long>(strideA), static_cast<int>(nCubes));
		else
			StaticAssertFail<RealT>();

		return device::cuda::CheckForErrors();
	}

	template bool SubMultiply(float* const __restrict, const std::size_t, const float* const __restrict, const std::size_t, const float* const __restrict, const std::size_t,
							  const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const MatrixOperation, const float, const float) noexcept;
	template bool SubMultiply(double* const __restrict, const std::size_t, const double* const __restrict, const std::size_t, const double* const __restrict, const std::size_t,
							  const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const MatrixOperation, const double, const double) noexcept;

	template bool BatchedMultiply(float* const __restrict, const std::size_t, const std::size_t, const float* const __restrict, const std::size_t, const std::size_t,
								  const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
								  const MatrixOperation, const MatrixOperation, const float, const float) noexcept;
	template bool BatchedMultiply(double* const __restrict, const std::size_t, const std::size_t, const double* const __restrict, const std::size_t, const std::size_t,
								  const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
								  const MatrixOperation, const MatrixOperation, const double, const double) noexcept;
}	 // namespace la::routines::cuda
