#include "Lapack.h"
#include "IgnoreWarning.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <cstdint>
#include <type_traits>

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseQrSolve(const RealT* const __restrict values, const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRows,
									 const std::size_t nnz, const RealT* const __restrict b, const std::size_t nCols, const std::size_t ldB, RealT* const __restrict x,
									 const std::size_t ldX) noexcept
	{
		LA_ASSUME(values != nullptr);
		LA_ASSUME(colIndices != nullptr);
		LA_ASSUME(rowPtr != nullptr);
		LA_ASSUME(b != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
#if defined(CUDA_HAS_CUDSS) && CUDA_HAS_CUDSS
		const auto& handle = detail::CudssHandle();
		cudssConfig_t solverConfig = nullptr;
		cudssData_t solverData = nullptr;
		if (cudssConfigCreate(&solverConfig) != CUDSS_STATUS_SUCCESS || cudssDataCreate(handle, &solverData) != CUDSS_STATUS_SUCCESS)
		{
			if (solverData)
				cudssDataDestroy(handle, solverData);
			if (solverConfig)
				cudssConfigDestroy(solverConfig);
			return false;
		}
		int irSteps = 2;
		cudssConfigSet(solverConfig, CUDSS_CONFIG_IR_N_STEPS, &irSteps, sizeof(irSteps));

		const cudaDataType_t valueType = std::is_same_v<RealT, float> ? CUDA_R_32F : CUDA_R_64F;
		cudssMatrix_t matA = nullptr;
		cudssMatrix_t matB = nullptr;
		cudssMatrix_t matX = nullptr;
		const auto statusCreateA = cudssMatrixCreateCsr(&matA, static_cast<std::int64_t>(nRows), static_cast<std::int64_t>(nRows), static_cast<std::int64_t>(nnz),
														const_cast<int*>(rowPtr), nullptr, const_cast<int*>(colIndices), const_cast<RealT*>(values),
														CUDA_R_32I, CUDA_R_32I, valueType, CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO);
		const auto statusCreateB = cudssMatrixCreateDn(&matB, static_cast<std::int64_t>(nRows), static_cast<std::int64_t>(nCols), static_cast<std::int64_t>(ldB),
													   const_cast<RealT*>(b), valueType, CUDSS_LAYOUT_COL_MAJOR);
		const auto statusCreateX = cudssMatrixCreateDn(&matX, static_cast<std::int64_t>(nRows), static_cast<std::int64_t>(nCols), static_cast<std::int64_t>(ldX),
													   x, valueType, CUDSS_LAYOUT_COL_MAJOR);

		bool ok = (statusCreateA == CUDSS_STATUS_SUCCESS) && (statusCreateB == CUDSS_STATUS_SUCCESS) && (statusCreateX == CUDSS_STATUS_SUCCESS);
		if (ok)
			ok = (cudssExecute(handle, CUDSS_PHASE_ANALYSIS, solverConfig, solverData, matA, matX, matB) == CUDSS_STATUS_SUCCESS);
		if (ok)
			ok = (cudssExecute(handle, CUDSS_PHASE_FACTORIZATION, solverConfig, solverData, matA, matX, matB) == CUDSS_STATUS_SUCCESS);
		if (ok)
			ok = (cudssExecute(handle, CUDSS_PHASE_SOLVE, solverConfig, solverData, matA, matX, matB) == CUDSS_STATUS_SUCCESS);

		if (matX)
			cudssMatrixDestroy(matX);
		if (matB)
			cudssMatrixDestroy(matB);
		if (matA)
			cudssMatrixDestroy(matA);
		cudssDataDestroy(handle, solverData);
		cudssConfigDestroy(solverConfig);
		if (!ok)
			return false;
#else
		const auto& handle = detail::CusolverSparseHandle();
		const auto& description = detail::CsrMatrixDescription();
		static constexpr auto metisReordering = 3;
		int singularity = 0;
		for (std::size_t j = 0; j < nCols; ++j)
		{
			IGNORE_WARNING_PUSH()
			IGNORE_WARNING("-Wdeprecated-declarations")
			if constexpr (std::is_same_v<RealT, float>)
			{
				static constexpr auto tolerance = 1e-7f;
				if (cusolverSpScsrlsvqr(handle, static_cast<int>(nRows), static_cast<int>(nnz), description, values, rowPtr, colIndices, b + j * ldB, tolerance, metisReordering,
										x + j * ldX, &singularity) != cusolverStatus_t::CUSOLVER_STATUS_SUCCESS)
					return false;
			}
			else if constexpr (std::is_same_v<RealT, double>)
			{
				static constexpr auto tolerance = 1e-15;
				if (cusolverSpDcsrlsvqr(handle, static_cast<int>(nRows), static_cast<int>(nnz), description, values, rowPtr, colIndices, b + j * ldB, tolerance, metisReordering,
										x + j * ldX, &singularity) != cusolverStatus_t::CUSOLVER_STATUS_SUCCESS)
					return false;
			}
			else
				StaticAssertFail<RealT>();
			IGNORE_WARNING_POP()
		}
#endif

		return device::cuda::CheckForErrors();
	}

	template bool SparseQrSolve(const float* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t,
								const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t) noexcept;
	template bool SparseQrSolve(const double* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t,
								const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t) noexcept;
}	 // namespace la::routines::cuda
