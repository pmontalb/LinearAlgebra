#include "Lapack.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"
#include "Routines/Device/Cuda/MemoryManager.h"

#include <type_traits>

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool LuFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, int* const __restrict pivot) noexcept
	{
		LA_ASSUME(A != nullptr && pivot != nullptr && nRows > 0);
		const auto& handle = detail::CusolverDenseHandle();

		int* info = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess)
			return false;

		int bufferSize = 0;
		RealT* workBuffer = nullptr;
		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusolverDnSgetrf_bufferSize(handle, static_cast<int>(nRows), static_cast<int>(nRows), A, static_cast<int>(ldA), &bufferSize) != CUSOLVER_STATUS_SUCCESS)
				return false;
			if (cudaMalloc(&workBuffer, static_cast<std::size_t>(bufferSize) * sizeof(RealT)) != cudaSuccess)
				return false;
			if (cusolverDnSgetrf(handle, static_cast<int>(nRows), static_cast<int>(nRows), A, static_cast<int>(ldA), workBuffer, pivot, info) != CUSOLVER_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusolverDnDgetrf_bufferSize(handle, static_cast<int>(nRows), static_cast<int>(nRows), A, static_cast<int>(ldA), &bufferSize) != CUSOLVER_STATUS_SUCCESS)
				return false;
			if (cudaMalloc(&workBuffer, static_cast<std::size_t>(bufferSize) * sizeof(RealT)) != cudaSuccess)
				return false;
			if (cusolverDnDgetrf(handle, static_cast<int>(nRows), static_cast<int>(nRows), A, static_cast<int>(ldA), workBuffer, pivot, info) != CUSOLVER_STATUS_SUCCESS)
				return false;
		}
		else
			StaticAssertFail<RealT>();

		cudaFree(workBuffer);
		cudaFree(info);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool LuSolve(const RealT* const __restrict luFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
							   const std::size_t nColsRhs, const std::size_t ldRhs, const int* const __restrict pivot, const MatrixOperation opA) noexcept
	{
		LA_ASSUME(luFactorization != nullptr && rhs != nullptr && pivot != nullptr && nRows > 0 && nColsRhs > 0);
		const auto& handle = detail::CusolverDenseHandle();

		int* info = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess)
			return false;

		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusolverDnSgetrs(handle, cublasOperation[static_cast<unsigned>(opA)], static_cast<int>(nRows), static_cast<int>(nColsRhs), luFactorization, static_cast<int>(ldA),
								 pivot, rhs, static_cast<int>(ldRhs), info) != CUSOLVER_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusolverDnDgetrs(handle, cublasOperation[static_cast<unsigned>(opA)], static_cast<int>(nRows), static_cast<int>(nColsRhs), luFactorization, static_cast<int>(ldA),
								 pivot, rhs, static_cast<int>(ldRhs), info) != CUSOLVER_STATUS_SUCCESS)
				return false;
		}
		else
			StaticAssertFail<RealT>();

		cudaFree(info);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool QrFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict tau, std::uintptr_t& workPtr,
									   std::size_t& workSize) noexcept
	{
		LA_ASSUME(A != nullptr && tau != nullptr && nRows > 0);
		const auto& handle = detail::CusolverDenseHandle();

		int* info = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess)
			return false;

		int bufferSize = 0;
		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusolverDnSgeqrf_bufferSize(handle, static_cast<int>(nRows), static_cast<int>(nRows), A, static_cast<int>(ldA), &bufferSize) != CUSOLVER_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusolverDnDgeqrf_bufferSize(handle, static_cast<int>(nRows), static_cast<int>(nRows), A, static_cast<int>(ldA), &bufferSize) != CUSOLVER_STATUS_SUCCESS)
				return false;
		}
		else
			StaticAssertFail<RealT>();

		if (workSize != static_cast<std::size_t>(bufferSize))
		{
			if (workPtr != 0)
			{
				void* oldPtr = reinterpret_cast<void*>(workPtr);
				if (!Free(oldPtr))
					return false;
				workPtr = 0;
			}
			workSize = static_cast<std::size_t>(bufferSize);
			void* ptr = nullptr;
			if (!Alloc(ptr, workSize * sizeof(RealT)))
				return false;
			workPtr = reinterpret_cast<std::uintptr_t>(ptr);
		}

		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusolverDnSgeqrf(handle, static_cast<int>(nRows), static_cast<int>(nRows), A, static_cast<int>(ldA), tau, reinterpret_cast<RealT*>(workPtr), bufferSize, info) !=
				CUSOLVER_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusolverDnDgeqrf(handle, static_cast<int>(nRows), static_cast<int>(nRows), A, static_cast<int>(ldA), tau, reinterpret_cast<RealT*>(workPtr), bufferSize, info) !=
				CUSOLVER_STATUS_SUCCESS)
				return false;
		}

		cudaFree(info);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool QrSolve(const RealT* const __restrict qrFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
							   const std::size_t nColsRhs, const std::size_t ldRhs, const RealT* const __restrict tau, const std::uintptr_t workPtrIn, const std::size_t workSizeIn,
							   const MatrixOperation opA) noexcept
	{
		LA_ASSUME(qrFactorization != nullptr && rhs != nullptr && tau != nullptr && nRows > 0 && nColsRhs > 0);
		const auto& cublasHandle = detail::CublasHandle();
		const auto& solverHandle = detail::CusolverDenseHandle();

		int* info = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess)
			return false;

		static constexpr auto one = RealT(1);

		int lwork = 0;
		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusolverDnSormqr_bufferSize(solverHandle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, static_cast<int>(nRows), static_cast<int>(nColsRhs), static_cast<int>(nRows),
											qrFactorization, static_cast<int>(ldA), tau, rhs, static_cast<int>(ldRhs), &lwork) != CUSOLVER_STATUS_SUCCESS)
			{
				cudaFree(info);
				return false;
			}
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusolverDnDormqr_bufferSize(solverHandle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, static_cast<int>(nRows), static_cast<int>(nColsRhs), static_cast<int>(nRows),
											qrFactorization, static_cast<int>(ldA), tau, rhs, static_cast<int>(ldRhs), &lwork) != CUSOLVER_STATUS_SUCCESS)
			{
				cudaFree(info);
				return false;
			}
		}
		else
			StaticAssertFail<RealT>();

		void* localWork = nullptr;
		auto* workPtr = reinterpret_cast<RealT*>(workPtrIn);
		auto workSize = workSizeIn;
		if (static_cast<std::size_t>(lwork) > workSize)
		{
			workSize = static_cast<std::size_t>(lwork);
			if (cudaMalloc(&localWork, workSize * sizeof(RealT)) != cudaSuccess)
			{
				cudaFree(info);
				return false;
			}
			workPtr = static_cast<RealT*>(localWork);
		}

		bool ok = true;
		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusolverDnSormqr(solverHandle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, static_cast<int>(nRows), static_cast<int>(nColsRhs), static_cast<int>(nRows), qrFactorization,
								 static_cast<int>(ldA), tau, rhs, static_cast<int>(ldRhs), workPtr, static_cast<int>(workSize), info) != CUSOLVER_STATUS_SUCCESS)
				ok = false;

			if (ok && cublasStrsm(cublasHandle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, cublasOperation[static_cast<unsigned>(opA)], CUBLAS_DIAG_NON_UNIT,
								  static_cast<int>(nRows), static_cast<int>(nColsRhs), &one, qrFactorization, static_cast<int>(ldA), rhs,
								  static_cast<int>(ldRhs)) != CUBLAS_STATUS_SUCCESS)
				ok = false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusolverDnDormqr(solverHandle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, static_cast<int>(nRows), static_cast<int>(nColsRhs), static_cast<int>(nRows), qrFactorization,
								 static_cast<int>(ldA), tau, rhs, static_cast<int>(ldRhs), workPtr, static_cast<int>(workSize), info) != CUSOLVER_STATUS_SUCCESS)
				ok = false;

			if (ok && cublasDtrsm(cublasHandle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, cublasOperation[static_cast<unsigned>(opA)], CUBLAS_DIAG_NON_UNIT,
								  static_cast<int>(nRows), static_cast<int>(nColsRhs), &one, qrFactorization, static_cast<int>(ldA), rhs,
								  static_cast<int>(ldRhs)) != CUBLAS_STATUS_SUCCESS)
				ok = false;
		}

		if (localWork != nullptr)
			cudaFree(localWork);
		cudaFree(info);

		return ok && device::cuda::CheckForErrors();
	}

	template bool LuFactorization(float* const __restrict, const std::size_t, const std::size_t, int* const __restrict) noexcept;
	template bool LuFactorization(double* const __restrict, const std::size_t, const std::size_t, int* const __restrict) noexcept;

	template bool LuSolve(const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
						  const int* const __restrict, const MatrixOperation) noexcept;
	template bool LuSolve(const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
						  const int* const __restrict, const MatrixOperation) noexcept;

	template bool QrFactorization(float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, std::uintptr_t&, std::size_t&) noexcept;
	template bool QrFactorization(double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, std::uintptr_t&, std::size_t&) noexcept;

	template bool QrSolve(const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
						  const float* const __restrict, const std::uintptr_t, const std::size_t, const MatrixOperation) noexcept;
	template bool QrSolve(const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
						  const double* const __restrict, const std::uintptr_t, const std::size_t, const MatrixOperation) noexcept;
}	 // namespace la::routines::cuda
