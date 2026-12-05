#include "BlasExtensions.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <type_traits>

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool AddEqualMatrix(RealT* const __restrict A, const RealT* const __restrict B, const std::size_t nRows, const std::size_t nCols, const std::size_t ldA,
									  const std::size_t ldB, const MatrixOperation opA, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		const auto& handle = detail::CublasHandle();
		if constexpr (std::is_same_v<RealT, float>)
			cublasSgeam(handle, cublasOperation[static_cast<unsigned>(opA)], cublasOperation[static_cast<unsigned>(opB)], static_cast<int>(nRows), static_cast<int>(nCols), &alpha,
						A, static_cast<int>(ldA), &beta, B, static_cast<int>(ldB), A, static_cast<int>(ldA));
		else if constexpr (std::is_same_v<RealT, double>)
			cublasDgeam(handle, cublasOperation[static_cast<unsigned>(opA)], cublasOperation[static_cast<unsigned>(opB)], static_cast<int>(nRows), static_cast<int>(nCols), &alpha,
						A, static_cast<int>(ldA), &beta, B, static_cast<int>(ldB), A, static_cast<int>(ldA));
		else
			StaticAssertFail<RealT>();
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool KroneckerProduct(RealT* const __restrict A, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t nRows,
										const std::size_t nCols, const std::size_t ldA, const RealT alpha) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(y != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		const auto& handle = detail::CublasHandle();

		if constexpr (std::is_same_v<RealT, float>)
			cublasSger(handle, static_cast<int>(nRows), static_cast<int>(nCols), &alpha, x, 1, y, 1, A, static_cast<int>(ldA));
		else if constexpr (std::is_same_v<RealT, double>)
			cublasDger(handle, static_cast<int>(nRows), static_cast<int>(nCols), &alpha, x, 1, y, 1, A, static_cast<int>(ldA));
		else
			StaticAssertFail<RealT>();

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool Transpose(RealT* const __restrict out, const RealT* const __restrict in, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
								 const std::size_t ldIn) noexcept
	{
		LA_ASSUME(out != nullptr);
		LA_ASSUME(in != nullptr);
		LA_ASSUME(out != in);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		static constexpr auto zero = RealT(0);
		static constexpr auto one = RealT(1);

		const auto& handle = detail::CublasHandle();
		if constexpr (std::is_same_v<RealT, float>)
		{
			cublasSgeam(handle, cublasOperation_t::CUBLAS_OP_T, cublasOperation_t::CUBLAS_OP_N, static_cast<int>(nCols), static_cast<int>(nRows), &one, in,
						static_cast<int>(ldIn), &zero, out, static_cast<int>(ldOut), out, static_cast<int>(ldOut));
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			cublasDgeam(handle, cublasOperation_t::CUBLAS_OP_T, cublasOperation_t::CUBLAS_OP_N, static_cast<int>(nCols), static_cast<int>(nRows), &one, in,
						static_cast<int>(ldIn), &zero, out, static_cast<int>(ldOut), out, static_cast<int>(ldOut));
		}
		else
			StaticAssertFail<RealT>();

		return device::cuda::CheckForErrors();
	}

	template bool AddEqualMatrix(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
								 const MatrixOperation, const MatrixOperation, const float, const float) noexcept;
	template bool AddEqualMatrix(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
								 const MatrixOperation, const MatrixOperation, const double, const double) noexcept;

	template bool KroneckerProduct(float* const __restrict, const float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t,
								   const std::size_t, const float) noexcept;
	template bool KroneckerProduct(double* const __restrict, const double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t,
								   const std::size_t, const double) noexcept;

	template bool Transpose(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t) noexcept;
	template bool Transpose(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t) noexcept;
}	 // namespace la::routines::cuda
