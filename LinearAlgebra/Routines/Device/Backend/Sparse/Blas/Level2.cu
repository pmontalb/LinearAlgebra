#include "Level2.h"
#include "Enums/MathDomain.h"
#include "Routines/Device/Backend/Sparse/CuSparseCsrHandle.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"
#include "Routines/Device/Cuda/MemoryManager.h"

#include <algorithm>
#include <array>

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseDot(RealT* const __restrict y, const std::size_t sizeY, const std::uintptr_t csrHandle, const RealT* const __restrict values,
								 const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRows, const std::size_t nCols,
								 const std::size_t nnz, const RealT* const __restrict x, const std::size_t sizeX, std::uintptr_t& workPtr, std::size_t& workSize,
								 const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(y != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(sizeY > 0);
		LA_ASSUME(sizeX > 0);
		const auto& cuSparseHandle = detail::CusparseHandle();
		constexpr auto domain = DomainTypeTraits<RealT>::Domain;

		cusparseDnVecDescr_t xDescr;
		cusparseCreateDnVec(&xDescr, static_cast<std::int64_t>(sizeX), const_cast<RealT*>(x), detail::CuSparseTraits<domain>::Type);

		cusparseDnVecDescr_t yDescr;
		cusparseCreateDnVec(&yDescr, static_cast<std::int64_t>(sizeY), y, detail::CuSparseTraits<domain>::Type);

		// CUDA 12.4 caches NON_TRANSPOSE metadata on cusparseSpMatDescr_t, corrupting subsequent TRANSPOSE SpMV calls on the same handle.
		std::uintptr_t sparseHandle = csrHandle;
		std::uintptr_t transposeHandle = 0;
		if (opA == MatrixOperation::Transpose)
		{
			if (!AllocateCsrHandle(transposeHandle, values, colIndices, rowPtr, nRows, nCols, nnz))
				return false;
			sparseHandle = transposeHandle;
		}

		static constexpr auto spmvAlg = cusparseSpMVAlg_t::CUSPARSE_SPMV_CSR_ALG1;
		if (workSize == 0)
		{
			cusparseSpMV_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opA)], &alpha, reinterpret_cast<cusparseSpMatDescr_t>(sparseHandle), xDescr, &beta, yDescr,
									detail::CuSparseTraits<domain>::Type, spmvAlg, &workSize);
			if (workSize > 0)
			{
				void* ptr = nullptr;
				if (!Alloc(ptr, workSize))
					return false;
				workPtr = reinterpret_cast<std::uintptr_t>(ptr);
			}
		}
		else
		{
#ifndef NDEBUG
			std::size_t bufferSize;
			cusparseSpMV_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opA)], &alpha, reinterpret_cast<cusparseSpMatDescr_t>(sparseHandle), xDescr, &beta, yDescr,
									detail::CuSparseTraits<domain>::Type, spmvAlg, &bufferSize);
			LA_ASSUME(bufferSize == workSize);
#endif
		}

		if (cusparseSpMV(cuSparseHandle, cusparseOperation[static_cast<int>(opA)], &alpha, reinterpret_cast<cusparseSpMatDescr_t>(sparseHandle), xDescr, &beta, yDescr,
						 detail::CuSparseTraits<domain>::Type, spmvAlg, reinterpret_cast<void*>(workPtr)) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		if (opA == MatrixOperation::Transpose && !FreeCsrHandle<RealT>(transposeHandle))
			return false;

		cusparseDestroyDnVec(xDescr);
		cusparseDestroyDnVec(yDescr);

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool BatchedSparseDot(RealT* const __restrict y, const std::size_t ldY, const std::size_t nRowsY, const RealT* const __restrict values,
										const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRowsA, const std::size_t nColsA,
										const std::size_t nnzPerCube, const std::size_t nCubes, const RealT* const __restrict x, const std::size_t ldX, const std::size_t nRowsX,
										const std::size_t strideRowsA, const std::size_t strideValuesA, const std::size_t strideX, const MatrixOperation opA, const RealT alpha,
										const RealT beta) noexcept
	{
		LA_ASSUME(y != nullptr);
		LA_ASSUME(values != nullptr);
		LA_ASSUME(colIndices != nullptr);
		LA_ASSUME(rowPtr != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(nRowsA > 0);
		LA_ASSUME(nColsA > 0);
		LA_ASSUME(nCubes > 0);
		constexpr auto domain = DomainTypeTraits<RealT>::Domain;

		static constexpr auto nStreams = 32;
		cudaStream_t streams[nStreams];

		for (std::size_t i = 0; i < nStreams; i++)
		{
			if (cudaStreamCreate(&streams[i]) != cudaError_t::cudaSuccess)
				return false;
		}

		const auto nCubesPerStream = (nCubes + nStreams) / nStreams;
		const auto& cusparseHandle = detail::CusparseHandle();

		const auto spmvAlg = cusparseSpMVAlg_t::CUSPARSE_SPMV_ALG_DEFAULT;
		std::uintptr_t workPtr = 0;
		std::size_t workSize = 0;
		{
			cusparseDnVecDescr_t xDescr;
			cusparseCreateDnVec(&xDescr, static_cast<std::int64_t>(nRowsX), const_cast<RealT*>(x), detail::CuSparseTraits<domain>::Type);

			cusparseDnVecDescr_t yDescr;
			cusparseCreateDnVec(&yDescr, static_cast<std::int64_t>(nRowsY), y, detail::CuSparseTraits<domain>::Type);

			std::uintptr_t aHandle = 0;
			if (!AllocateCsrHandle(aHandle, values, colIndices, rowPtr, nRowsA, nColsA, nnzPerCube))
				return false;
			cusparseSpMV_bufferSize(cusparseHandle, cusparseOperation[static_cast<int>(opA)], &alpha, reinterpret_cast<cusparseSpMatDescr_t>(aHandle), xDescr, &beta, yDescr,
									detail::CuSparseTraits<domain>::Type, spmvAlg, &workSize);
			if (workSize > 0)
			{
				void* ptr = nullptr;
				if (!Alloc(ptr, workSize))
					return false;
				workPtr = reinterpret_cast<std::uintptr_t>(ptr);
			}
			if (!FreeCsrHandle<RealT>(aHandle))
				return false;
			cusparseDestroyDnVec(xDescr);
			cusparseDestroyDnVec(yDescr);
		}

		const bool yNeedsAlign = ((ldY * sizeof(RealT)) % 16 != 0) || ((reinterpret_cast<std::uintptr_t>(y) & 15) != 0);
		const bool xNeedsAlign = ((ldX * sizeof(RealT)) % 16 != 0) || ((reinterpret_cast<std::uintptr_t>(x) & 15) != 0);

		std::array<RealT*, nStreams> alignedY {};
		std::array<RealT*, nStreams> alignedX {};

		std::size_t cubeStart = 0;
		std::size_t cubeEnd = nCubesPerStream;

		for (std::size_t i = 0; i < nStreams; i++)
		{
			if (cusparseSetStream(cusparseHandle, streams[i]) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;

			if (yNeedsAlign && cudaMalloc(&alignedY[i], nRowsY * sizeof(RealT)) != cudaSuccess)
				return false;
			if (xNeedsAlign && cudaMalloc(&alignedX[i], nRowsX * sizeof(RealT)) != cudaSuccess)
				return false;

			for (std::size_t j = cubeStart; j < cubeEnd; ++j)
			{
				RealT* const yCol = y + j * ldY;
				const RealT* const xCol = x + (strideX > 0 ? j * ldX : 0);
				const std::size_t aIdx = (strideRowsA > 0 || strideValuesA > 0) ? j : 0;
				const RealT* const aVal = values + aIdx * strideValuesA;
				const int* const aCol = colIndices + aIdx * strideValuesA;
				const int* const aRow = rowPtr + aIdx * strideRowsA;

				std::uintptr_t aHandle = 0;
				if (!AllocateCsrHandle(aHandle, aVal, aCol, aRow, nRowsA, nColsA, nnzPerCube))
					return false;

				RealT* const targetY = (yNeedsAlign && ((reinterpret_cast<std::uintptr_t>(yCol) & 15) != 0)) ? alignedY[i] : yCol;
				const RealT* const targetX = (xNeedsAlign && ((reinterpret_cast<std::uintptr_t>(xCol) & 15) != 0)) ? alignedX[i] : xCol;

				if (targetX != xCol)
				{
					if (cudaMemcpyAsync(alignedX[i], xCol, nRowsX * sizeof(RealT), cudaMemcpyDeviceToDevice, streams[i]) != cudaError_t::cudaSuccess)
						return false;
				}
				if (targetY != yCol && beta != RealT(0))
				{
					if (cudaMemcpyAsync(alignedY[i], yCol, nRowsY * sizeof(RealT), cudaMemcpyDeviceToDevice, streams[i]) != cudaError_t::cudaSuccess)
						return false;
				}

				if (!SparseDot(targetY, nRowsY, aHandle, aVal, aCol, aRow, nRowsA, nColsA, nnzPerCube, targetX, nRowsX, workPtr, workSize, opA, alpha, beta))
					return false;

				if (targetY != yCol)
				{
					if (cudaMemcpyAsync(yCol, alignedY[i], nRowsY * sizeof(RealT), cudaMemcpyDeviceToDevice, streams[i]) != cudaError_t::cudaSuccess)
						return false;
				}

				if (!FreeCsrHandle<RealT>(aHandle))
					return false;
			}

			cubeStart = cubeEnd;
			cubeEnd = std::min(cubeEnd + nCubesPerStream, nCubes);

			if (cubeStart == nCubes)
				break;
		}

		for (std::size_t i = 0; i < nStreams; ++i)
		{
			if (alignedY[i] != nullptr)
				cudaFree(alignedY[i]);
			if (alignedX[i] != nullptr)
				cudaFree(alignedX[i]);
		}

		if (workPtr != 0)
		{
			void* ptr = reinterpret_cast<void*>(workPtr);
			if (!Free(ptr))
				return false;
		}

		for (std::size_t i = 0; i < nStreams; i++)
		{
			if (cudaStreamDestroy(streams[i]) != cudaError_t::cudaSuccess)
				return false;
		}

		if (cusparseSetStream(cusparseHandle, nullptr) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		device::cuda::Synchronize();
		return device::cuda::CheckForErrors();
	}

	template bool SparseDot(float* const __restrict, const std::size_t, const std::uintptr_t, const float* const __restrict, const int* const __restrict,
							const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float* const __restrict, const std::size_t, std::uintptr_t&,
							std::size_t&, const MatrixOperation, const float, const float) noexcept;
	template bool SparseDot(double* const __restrict, const std::size_t, const std::uintptr_t, const double* const __restrict, const int* const __restrict,
							const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double* const __restrict, const std::size_t,
							std::uintptr_t&, std::size_t&, const MatrixOperation, const double, const double) noexcept;

	template bool BatchedSparseDot(float* const __restrict, const std::size_t, const std::size_t, const float* const __restrict, const int* const __restrict,
								   const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const float* const __restrict,
								   const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const float,
								   const float) noexcept;
	template bool BatchedSparseDot(double* const __restrict, const std::size_t, const std::size_t, const double* const __restrict, const int* const __restrict,
								   const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const double* const __restrict,
								   const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const double,
								   const double) noexcept;
}	 // namespace la::routines::cuda
