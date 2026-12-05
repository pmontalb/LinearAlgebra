#include "Level2.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <type_traits>

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool Dot(RealT* const __restrict y, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols, const std::size_t ldA,
						   const RealT* const __restrict x, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(y != nullptr);
		LA_ASSUME(A != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		const auto& handle = detail::CublasHandle();

		if constexpr (std::is_same_v<RealT, float>)
			cublasSgemv(handle, cublasOperation[static_cast<unsigned>(opA)], static_cast<int>(nRows), static_cast<int>(nCols), &alpha, A, static_cast<int>(ldA), x, 1, &beta, y, 1);
		else if constexpr (std::is_same_v<RealT, double>)
			cublasDgemv(handle, cublasOperation[static_cast<unsigned>(opA)], static_cast<int>(nRows), static_cast<int>(nCols), &alpha, A, static_cast<int>(ldA), x, 1, &beta, y, 1);
		else
			StaticAssertFail<RealT>();

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool TriangularSolve(RealT* const __restrict b, const RealT* const __restrict A, const std::size_t n, const std::size_t ldA, const std::size_t incB,
									   const TriangularMatrixType triType, const DiagonalType diagType, const MatrixOperation opA) noexcept
	{
		LA_ASSUME(b != nullptr);
		LA_ASSUME(A != nullptr);
		LA_ASSUME(n > 0);
		const auto& handle = detail::CublasHandle();
		const auto uplo = (triType == TriangularMatrixType::Upper) ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
		const auto diag = (diagType == DiagonalType::Unit) ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT;

		if constexpr (std::is_same_v<RealT, float>)
			cublasStrsv(handle, uplo, cublasOperation[static_cast<unsigned>(opA)], diag, static_cast<int>(n), A, static_cast<int>(ldA), b, static_cast<int>(incB));
		else if constexpr (std::is_same_v<RealT, double>)
			cublasDtrsv(handle, uplo, cublasOperation[static_cast<unsigned>(opA)], diag, static_cast<int>(n), A, static_cast<int>(ldA), b, static_cast<int>(incB));
		else
			StaticAssertFail<RealT>();

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool BatchedDot(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const std::size_t strideB,
								  const RealT* const __restrict C, const std::size_t strideC, const std::size_t nRowsB, const std::size_t nColsB, const std::size_t nCubes,
								  const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRowsB > 0);
		LA_ASSUME(nColsB > 0);
		LA_ASSUME(nCubes > 0);
		const auto& handle = detail::CublasHandle();

		if constexpr (std::is_same_v<RealT, float>)
			cublasSgemvStridedBatched(handle, cublasOperation[static_cast<unsigned>(opB)], static_cast<int>(nRowsB), static_cast<int>(nColsB), &alpha, B, static_cast<int>(ldB),
									  static_cast<long long>(strideB), C, 1, static_cast<long long>(strideC), &beta, A, 1, static_cast<long long>(ldA), static_cast<int>(nCubes));
		else if constexpr (std::is_same_v<RealT, double>)
			cublasDgemvStridedBatched(handle, cublasOperation[static_cast<unsigned>(opB)], static_cast<int>(nRowsB), static_cast<int>(nColsB), &alpha, B, static_cast<int>(ldB),
									  static_cast<long long>(strideB), C, 1, static_cast<long long>(strideC), &beta, A, 1, static_cast<long long>(ldA), static_cast<int>(nCubes));
		else
			StaticAssertFail<RealT>();

		return device::cuda::CheckForErrors();
	}

	template bool Dot(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float* const __restrict,
					  const MatrixOperation, const float, const float) noexcept;
	template bool Dot(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double* const __restrict,
					  const MatrixOperation, const double, const double) noexcept;

	template bool TriangularSolve(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const TriangularMatrixType,
								  const DiagonalType, const MatrixOperation) noexcept;
	template bool TriangularSolve(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const TriangularMatrixType,
								  const DiagonalType, const MatrixOperation) noexcept;

	template bool BatchedDot(float* const __restrict, const std::size_t, const float* const __restrict, const std::size_t, const std::size_t, const float* const __restrict,
							 const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const float, const float) noexcept;
	template bool BatchedDot(double* const __restrict, const std::size_t, const double* const __restrict, const std::size_t, const std::size_t, const double* const __restrict,
							 const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const double, const double) noexcept;
}	 // namespace la::routines::cuda
