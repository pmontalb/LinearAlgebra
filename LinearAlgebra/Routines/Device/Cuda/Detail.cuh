#pragma once

#include "Enums/MathDomain.h"
#include "Utilities/Assert.h"

#include <array>
#include <cublas_v2.h>
#include <cusolverDn.h>
#if defined(CUDA_HAS_CUDSS) && CUDA_HAS_CUDSS
	#include <cudss.h>
#else
	#include <cusolverSp.h>
#endif
#include <cusparse_v2.h>

namespace la::routines::cuda
{
	inline constexpr std::array<cublasOperation_t, 2> cublasOperation = { { CUBLAS_OP_N, CUBLAS_OP_T } };
	inline constexpr std::array<cusparseOperation_t, 2> cusparseOperation = { cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE, cusparseOperation_t::CUSPARSE_OPERATION_TRANSPOSE };

	namespace detail
	{
		const cublasHandle_t& CublasHandle();
		const cusolverDnHandle_t& CusolverDenseHandle();
#if defined(CUDA_HAS_CUDSS) && CUDA_HAS_CUDSS
		const cudssHandle_t& CudssHandle();
#else
		const cusolverSpHandle_t& CusolverSparseHandle();
#endif
		const cusparseHandle_t& CusparseHandle();
		const cusparseMatDescr_t& CsrMatrixDescription();

		template<MathDomain DomainT>
		struct CuSparseTraits;

		template<>
		struct CuSparseTraits<MathDomain::Int>
		{
			static constexpr auto Type = cudaDataType_t::CUDA_R_32I;
		};

		template<>
		struct CuSparseTraits<MathDomain::Float>
		{
			static constexpr auto Type = cudaDataType_t::CUDA_R_32F;
		};

		template<>
		struct CuSparseTraits<MathDomain::Double>
		{
			static constexpr auto Type = cudaDataType_t::CUDA_R_64F;
		};
	}	 // namespace detail

	namespace kernels
	{
		template<typename T>
		__global__ void AffineOperator(T* z, const T* x, const T* y, const std::size_t size, const T alpha, const T beta, const T gamma)
		{
			const auto idx = blockIdx.x * blockDim.x + threadIdx.x;
			if (idx < size)
				z[idx] = alpha * x[idx] + beta * y[idx] + gamma * z[idx];
		}

		template<typename T>
		__global__ void AffineOperator(T* z, const T* x, const T* y, const std::size_t nRows, const std::size_t nCols, const T alpha, const T beta, const T gamma)
		{
			const auto i = blockIdx.x * blockDim.x + threadIdx.x;
			const auto j = blockIdx.y * blockDim.y + threadIdx.y;
			if (i < nRows && j < nCols)
			{
				const auto idx = i + j * nRows;
				z[idx] = alpha * x[idx] + beta * y[idx] + gamma * z[idx];
			}
		}
	}	 // namespace kernels
}	 // namespace la::routines::cuda
