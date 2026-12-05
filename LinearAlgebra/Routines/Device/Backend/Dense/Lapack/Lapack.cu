#include "Lapack.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"
#include "Routines/Device/Cuda/MemoryManager.h"

#include <algorithm>
#include <limits>
#include <type_traits>

namespace la::routines::cuda
{
	namespace kernels
	{
		template<typename RealT>
		__global__ void ScaleRowsByInvSigmaKernel(RealT* const __restrict__ coeffs, const RealT* const __restrict__ sigma, const std::size_t k, const std::size_t nrhs,
												  const RealT rcond)
		{
			const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto col = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i < k && col < nrhs)
			{
				const auto threshold = rcond * sigma[0];
				const auto s = sigma[i];
				auto& val = coeffs[col * k + i];
				val = (s > threshold) ? (val / s) : RealT { 0 };
			}
		}
	}	 // namespace kernels
	namespace plu
	{
		template<typename RealT>
		[[nodiscard]] bool Factor(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, int* const __restrict pivot) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(pivot != nullptr);
		LA_ASSUME(nRows > 0);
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
		[[nodiscard]] bool Solve(const RealT* const __restrict luFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
								 const std::size_t nColsRhs, const std::size_t ldRhs, const int* const __restrict pivot, const MatrixOperation opA) noexcept
	{
		LA_ASSUME(luFactorization != nullptr);
		LA_ASSUME(rhs != nullptr);
		LA_ASSUME(pivot != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nColsRhs > 0);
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
	}	 // namespace plu

	namespace chol
	{
		template<typename RealT>
		[[nodiscard]] bool Factor(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(nRows > 0);
		const auto& handle = detail::CusolverDenseHandle();

		int* info = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess)
		{
			cudaFree(info);
			return false;
		}

		auto bufferSize = 0;
		RealT* workBuffer = nullptr;
		auto ok = true;
		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusolverDnSpotrf_bufferSize(handle, CUBLAS_FILL_MODE_LOWER, static_cast<int>(nRows), A, static_cast<int>(ldA), &bufferSize) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
			if (ok && cudaMalloc(&workBuffer, static_cast<std::size_t>(bufferSize) * sizeof(RealT)) != cudaSuccess)
				ok = false;
			if (ok && cusolverDnSpotrf(handle, CUBLAS_FILL_MODE_LOWER, static_cast<int>(nRows), A, static_cast<int>(ldA), workBuffer, bufferSize, info) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusolverDnDpotrf_bufferSize(handle, CUBLAS_FILL_MODE_LOWER, static_cast<int>(nRows), A, static_cast<int>(ldA), &bufferSize) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
			if (ok && cudaMalloc(&workBuffer, static_cast<std::size_t>(bufferSize) * sizeof(RealT)) != cudaSuccess)
				ok = false;
			if (ok && cusolverDnDpotrf(handle, CUBLAS_FILL_MODE_LOWER, static_cast<int>(nRows), A, static_cast<int>(ldA), workBuffer, bufferSize, info) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
		}
		else
			StaticAssertFail<RealT>();

		if (workBuffer != nullptr)
			cudaFree(workBuffer);
		cudaFree(info);
		return ok && device::cuda::CheckForErrors();
	}

		template<typename RealT>
		[[nodiscard]] bool Solve(const RealT* const __restrict cholFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
								 const std::size_t nColsRhs, const std::size_t ldRhs) noexcept
	{
		LA_ASSUME(cholFactorization != nullptr);
		LA_ASSUME(rhs != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nColsRhs > 0);
		const auto& handle = detail::CusolverDenseHandle();

		int* info = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess)
		{
			cudaFree(info);
			return false;
		}

		auto ok = true;
		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusolverDnSpotrs(handle, CUBLAS_FILL_MODE_LOWER, static_cast<int>(nRows), static_cast<int>(nColsRhs), cholFactorization, static_cast<int>(ldA), rhs,
								 static_cast<int>(ldRhs), info) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusolverDnDpotrs(handle, CUBLAS_FILL_MODE_LOWER, static_cast<int>(nRows), static_cast<int>(nColsRhs), cholFactorization, static_cast<int>(ldA), rhs,
								 static_cast<int>(ldRhs), info) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
		}
		else
			StaticAssertFail<RealT>();

		cudaFree(info);
		return ok && device::cuda::CheckForErrors();
	}
	}	 // namespace chol

	namespace qr
	{
		template<typename RealT>
		[[nodiscard]] bool Factor(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict tau, std::uintptr_t& workPtr,
								  std::size_t& workSize) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(tau != nullptr);
		LA_ASSUME(nRows > 0);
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
		[[nodiscard]] bool Solve(const RealT* const __restrict qrFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
								 const std::size_t nColsRhs, const std::size_t ldRhs, const RealT* const __restrict tau, const std::uintptr_t workPtrIn,
								 const std::size_t workSizeIn, const MatrixOperation opA) noexcept
	{
		LA_ASSUME(qrFactorization != nullptr);
		LA_ASSUME(rhs != nullptr);
		LA_ASSUME(tau != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nColsRhs > 0);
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

		template<typename RealT>
		[[nodiscard]] bool Solve(RealT* const __restrict B, const std::size_t nrhs, const std::size_t ldB, RealT* const __restrict A, const std::size_t m, const std::size_t n,
								 const std::size_t ldA, const MatrixOperation opA) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(B != nullptr);
		LA_ASSUME(m > 0);
		LA_ASSUME(n > 0);
		LA_ASSUME(nrhs > 0);
		const auto& cublasHandle = detail::CublasHandle();
		const auto& solverHandle = detail::CusolverDenseHandle();
		const auto k = std::min(m, n);

		int* info = nullptr;
		RealT* tau = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess || cudaMalloc(&tau, k * sizeof(RealT)) != cudaSuccess)
		{
			cudaFree(tau);
			cudaFree(info);
			return false;
		}

		auto lworkGeqrf = 0;
		auto lworkOrmqr = 0;
		auto ok = true;
		const auto ormqrOp = (opA == MatrixOperation::NoOp) ? CUBLAS_OP_T : CUBLAS_OP_N;
		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusolverDnSgeqrf_bufferSize(solverHandle, static_cast<int>(m), static_cast<int>(n), A, static_cast<int>(ldA), &lworkGeqrf) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
			if (ok && cusolverDnSormqr_bufferSize(solverHandle, CUBLAS_SIDE_LEFT, ormqrOp, static_cast<int>(m), static_cast<int>(nrhs), static_cast<int>(k), A,
												  static_cast<int>(ldA), tau, B, static_cast<int>(ldB), &lworkOrmqr) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusolverDnDgeqrf_bufferSize(solverHandle, static_cast<int>(m), static_cast<int>(n), A, static_cast<int>(ldA), &lworkGeqrf) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
			if (ok && cusolverDnDormqr_bufferSize(solverHandle, CUBLAS_SIDE_LEFT, ormqrOp, static_cast<int>(m), static_cast<int>(nrhs), static_cast<int>(k), A,
												  static_cast<int>(ldA), tau, B, static_cast<int>(ldB), &lworkOrmqr) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
		}
		else
			StaticAssertFail<RealT>();

		const auto lwork = std::max(lworkGeqrf, lworkOrmqr);
		RealT* work = nullptr;
		if (ok && cudaMalloc(&work, static_cast<std::size_t>(std::max(lwork, 1)) * sizeof(RealT)) != cudaSuccess)
			ok = false;

		static constexpr auto one = RealT(1);
		if (ok)
		{
			if constexpr (std::is_same_v<RealT, float>)
			{
				if (cusolverDnSgeqrf(solverHandle, static_cast<int>(m), static_cast<int>(n), A, static_cast<int>(ldA), tau, work, lwork, info) != CUSOLVER_STATUS_SUCCESS)
					ok = false;
				if (ok && opA == MatrixOperation::NoOp)
				{
					if (cusolverDnSormqr(solverHandle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, static_cast<int>(m), static_cast<int>(nrhs), static_cast<int>(k), A, static_cast<int>(ldA),
										 tau, B, static_cast<int>(ldB), work, lwork, info) != CUSOLVER_STATUS_SUCCESS)
						ok = false;
					if (ok && cublasStrsm(cublasHandle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, static_cast<int>(k), static_cast<int>(nrhs),
										  &one, A, static_cast<int>(ldA), B, static_cast<int>(ldB)) != CUBLAS_STATUS_SUCCESS)
						ok = false;
				}
				else if (ok)
				{
					if (cublasStrsm(cublasHandle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, static_cast<int>(k), static_cast<int>(nrhs), &one, A,
									static_cast<int>(ldA), B, static_cast<int>(ldB)) != CUBLAS_STATUS_SUCCESS)
						ok = false;
					if (ok && cusolverDnSormqr(solverHandle, CUBLAS_SIDE_LEFT, CUBLAS_OP_N, static_cast<int>(m), static_cast<int>(nrhs), static_cast<int>(k), A, static_cast<int>(ldA),
											   tau, B, static_cast<int>(ldB), work, lwork, info) != CUSOLVER_STATUS_SUCCESS)
						ok = false;
				}
			}
			else if constexpr (std::is_same_v<RealT, double>)
			{
				if (cusolverDnDgeqrf(solverHandle, static_cast<int>(m), static_cast<int>(n), A, static_cast<int>(ldA), tau, work, lwork, info) != CUSOLVER_STATUS_SUCCESS)
					ok = false;
				if (ok && opA == MatrixOperation::NoOp)
				{
					if (cusolverDnDormqr(solverHandle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, static_cast<int>(m), static_cast<int>(nrhs), static_cast<int>(k), A, static_cast<int>(ldA),
										 tau, B, static_cast<int>(ldB), work, lwork, info) != CUSOLVER_STATUS_SUCCESS)
						ok = false;
					if (ok && cublasDtrsm(cublasHandle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, static_cast<int>(k), static_cast<int>(nrhs),
										  &one, A, static_cast<int>(ldA), B, static_cast<int>(ldB)) != CUBLAS_STATUS_SUCCESS)
						ok = false;
				}
				else if (ok)
				{
					if (cublasDtrsm(cublasHandle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, static_cast<int>(k), static_cast<int>(nrhs), &one, A,
									static_cast<int>(ldA), B, static_cast<int>(ldB)) != CUBLAS_STATUS_SUCCESS)
						ok = false;
					if (ok && cusolverDnDormqr(solverHandle, CUBLAS_SIDE_LEFT, CUBLAS_OP_N, static_cast<int>(m), static_cast<int>(nrhs), static_cast<int>(k), A, static_cast<int>(ldA),
											   tau, B, static_cast<int>(ldB), work, lwork, info) != CUSOLVER_STATUS_SUCCESS)
						ok = false;
				}
			}
		}

		if (work != nullptr)
			cudaFree(work);
		cudaFree(tau);
		cudaFree(info);
		return ok && device::cuda::CheckForErrors();
	}
	}	 // namespace qr

	namespace svd
	{
		template<typename RealT>
		[[nodiscard]] bool Factor(RealT* const __restrict A, const std::size_t m, const std::size_t n, const std::size_t ldA, RealT* const __restrict sigma,
								  RealT* const __restrict U, const std::size_t ldU, RealT* const __restrict VT, const std::size_t ldVT) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(sigma != nullptr);
		LA_ASSUME(U != nullptr);
		LA_ASSUME(VT != nullptr);
		LA_ASSUME(m > 0);
		LA_ASSUME(n > 0);
		const auto& handle = detail::CusolverDenseHandle();
		const auto k = std::min(m, n);

		int* info = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess)
		{
			cudaFree(info);
			return false;
		}

		auto lwork = 0;
		auto ok = true;
		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusolverDnSgesvd_bufferSize(handle, static_cast<int>(m), static_cast<int>(n), &lwork) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusolverDnDgesvd_bufferSize(handle, static_cast<int>(m), static_cast<int>(n), &lwork) != CUSOLVER_STATUS_SUCCESS)
				ok = false;
		}
		else
			StaticAssertFail<RealT>();

		RealT* work = nullptr;
		RealT* rwork = nullptr;
		if (ok && cudaMalloc(&work, static_cast<std::size_t>(std::max(lwork, 1)) * sizeof(RealT)) != cudaSuccess)
			ok = false;
		if (ok && k > 1 && cudaMalloc(&rwork, (k - 1) * sizeof(RealT)) != cudaSuccess)
			ok = false;

		if (ok)
		{
			if constexpr (std::is_same_v<RealT, float>)
			{
				if (cusolverDnSgesvd(handle, 'S', 'S', static_cast<int>(m), static_cast<int>(n), A, static_cast<int>(ldA), sigma, U, static_cast<int>(ldU), VT,
									 static_cast<int>(ldVT), work, lwork, rwork, info) != CUSOLVER_STATUS_SUCCESS)
					ok = false;
			}
			else if constexpr (std::is_same_v<RealT, double>)
			{
				if (cusolverDnDgesvd(handle, 'S', 'S', static_cast<int>(m), static_cast<int>(n), A, static_cast<int>(ldA), sigma, U, static_cast<int>(ldU), VT,
									 static_cast<int>(ldVT), work, lwork, rwork, info) != CUSOLVER_STATUS_SUCCESS)
					ok = false;
			}
		}

		if (rwork != nullptr)
			cudaFree(rwork);
		if (work != nullptr)
			cudaFree(work);
		cudaFree(info);
		return ok && device::cuda::CheckForErrors();
	}

		template<typename RealT>
		[[nodiscard]] bool Solve(RealT* const __restrict B, const std::size_t nrhs, const std::size_t ldB, const RealT* const __restrict sigma,
								 const RealT* const __restrict U, const std::size_t m, const std::size_t ldU, const RealT* const __restrict VT, const std::size_t n,
								 const std::size_t ldVT, const std::size_t k, const RealT singularValueTolerance) noexcept
	{
		LA_ASSUME(B != nullptr);
		LA_ASSUME(sigma != nullptr);
		LA_ASSUME(U != nullptr);
		LA_ASSUME(VT != nullptr);
		LA_ASSUME(m > 0);
		LA_ASSUME(n > 0);
		LA_ASSUME(k > 0);
		LA_ASSUME(nrhs > 0);
		const auto& cublasHandle = detail::CublasHandle();
		const auto effTol = (singularValueTolerance < RealT { 0 }) ? std::numeric_limits<RealT>::epsilon() : singularValueTolerance;

		RealT* coeffs = nullptr;
		if (cudaMalloc(&coeffs, k * nrhs * sizeof(RealT)) != cudaSuccess)
			return false;

		static constexpr auto one = RealT(1);
		static constexpr auto zero = RealT(0);
		auto ok = true;
		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cublasSgemm(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(k), static_cast<int>(nrhs), static_cast<int>(m), &one, U, static_cast<int>(ldU), B,
							static_cast<int>(ldB), &zero, coeffs, static_cast<int>(k)) != CUBLAS_STATUS_SUCCESS)
				ok = false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cublasDgemm(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(k), static_cast<int>(nrhs), static_cast<int>(m), &one, U, static_cast<int>(ldU), B,
							static_cast<int>(ldB), &zero, coeffs, static_cast<int>(k)) != CUBLAS_STATUS_SUCCESS)
				ok = false;
		}
		else
			StaticAssertFail<RealT>();

		if (ok)
		{
			static constexpr dim3 blockDim(16, 16);
			const dim3 gridDim(static_cast<unsigned int>((k + blockDim.x - 1) / blockDim.x), static_cast<unsigned int>((nrhs + blockDim.y - 1) / blockDim.y));
			kernels::ScaleRowsByInvSigmaKernel<RealT><<<gridDim, blockDim>>>(coeffs, sigma, k, nrhs, effTol);

			if constexpr (std::is_same_v<RealT, float>)
			{
				if (cublasSgemm(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(nrhs), static_cast<int>(k), &one, VT, static_cast<int>(ldVT), coeffs,
								static_cast<int>(k), &zero, B, static_cast<int>(ldB)) != CUBLAS_STATUS_SUCCESS)
					ok = false;
			}
			else if constexpr (std::is_same_v<RealT, double>)
			{
				if (cublasDgemm(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(nrhs), static_cast<int>(k), &one, VT, static_cast<int>(ldVT), coeffs,
								static_cast<int>(k), &zero, B, static_cast<int>(ldB)) != CUBLAS_STATUS_SUCCESS)
					ok = false;
			}
		}

		cudaFree(coeffs);
		return ok && device::cuda::CheckForErrors();
	}

		template<typename RealT>
		[[nodiscard]] bool Solve(RealT* const __restrict B, const std::size_t nrhs, const std::size_t ldB, RealT* const __restrict A, const std::size_t m, const std::size_t n,
								 const std::size_t ldA, RealT* const __restrict sigma, const RealT singularValueTolerance) noexcept
		{
			LA_ASSUME(A != nullptr);
			LA_ASSUME(B != nullptr);
			LA_ASSUME(sigma != nullptr);
			LA_ASSUME(m > 0);
			LA_ASSUME(n > 0);
			LA_ASSUME(nrhs > 0);
			const auto k = std::min(m, n);
			RealT* U = nullptr;
			RealT* VT = nullptr;
			if (cudaMalloc(&U, m * k * sizeof(RealT)) != cudaSuccess || cudaMalloc(&VT, k * n * sizeof(RealT)) != cudaSuccess)
			{
				cudaFree(U);
				cudaFree(VT);
				return false;
			}
			auto ok = Factor(A, m, n, ldA, sigma, U, m, VT, k);
			if (ok)
				ok = Solve(B, nrhs, ldB, sigma, U, m, m, VT, n, k, k, singularValueTolerance);
			cudaFree(U);
			cudaFree(VT);
			return ok;
		}
	}	 // namespace svd

	template bool plu::Factor(float* const __restrict, const std::size_t, const std::size_t, int* const __restrict) noexcept;
	template bool plu::Factor(double* const __restrict, const std::size_t, const std::size_t, int* const __restrict) noexcept;

	template bool plu::Solve(const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
							 const int* const __restrict, const MatrixOperation) noexcept;
	template bool plu::Solve(const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
							 const int* const __restrict, const MatrixOperation) noexcept;

	template bool chol::Factor(float* const __restrict, const std::size_t, const std::size_t) noexcept;
	template bool chol::Factor(double* const __restrict, const std::size_t, const std::size_t) noexcept;

	template bool chol::Solve(const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t) noexcept;
	template bool chol::Solve(const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t) noexcept;

	template bool qr::Factor(float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, std::uintptr_t&, std::size_t&) noexcept;
	template bool qr::Factor(double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, std::uintptr_t&, std::size_t&) noexcept;

	template bool qr::Solve(const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
							const float* const __restrict, const std::uintptr_t, const std::size_t, const MatrixOperation) noexcept;
	template bool qr::Solve(const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
							const double* const __restrict, const std::uintptr_t, const std::size_t, const MatrixOperation) noexcept;

	template bool qr::Solve(float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t, const std::size_t,
							const MatrixOperation) noexcept;
	template bool qr::Solve(double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t, const std::size_t,
							const MatrixOperation) noexcept;

	template bool svd::Factor(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, float* const __restrict, float* const __restrict,
							  const std::size_t, float* const __restrict, const std::size_t) noexcept;
	template bool svd::Factor(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, double* const __restrict, double* const __restrict,
							  const std::size_t, double* const __restrict, const std::size_t) noexcept;

	template bool svd::Solve(float* const __restrict, const std::size_t, const std::size_t, const float* const __restrict, const float* const __restrict, const std::size_t,
							 const std::size_t, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float) noexcept;
	template bool svd::Solve(double* const __restrict, const std::size_t, const std::size_t, const double* const __restrict, const double* const __restrict, const std::size_t,
							 const std::size_t, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double) noexcept;

	template bool svd::Solve(float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t, const std::size_t,
							 float* const __restrict, const float) noexcept;
	template bool svd::Solve(double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t, const std::size_t,
							 double* const __restrict, const double) noexcept;
}	 // namespace la::routines::cuda
