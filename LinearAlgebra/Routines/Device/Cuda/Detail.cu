#include "Detail.cuh"

namespace la::routines::cuda::detail
{
		const cublasHandle_t& CublasHandle()
		{
			static bool hasBeenInitialised = false;
			static cublasHandle_t cublasHandle;
			if (!hasBeenInitialised)
			{
				cublasCreate_v2(&cublasHandle);
				hasBeenInitialised = true;
			}
			return cublasHandle;
		}
		const cusolverDnHandle_t& CusolverDenseHandle()
		{
			static bool hasBeenInitialised = false;
			static cusolverDnHandle_t cusolverDenseHandle;
			if (!hasBeenInitialised)
			{
				cusolverDnCreate(&cusolverDenseHandle);
				hasBeenInitialised = true;
			}
			return cusolverDenseHandle;
		}
		const cusolverSpHandle_t& CusolverSparseHandle()
		{
			static bool hasBeenInitialised = false;
			static cusolverSpHandle_t cusolverSparseHandle;
			if (!hasBeenInitialised)
			{
				cusolverSpCreate(&cusolverSparseHandle);
				hasBeenInitialised = true;
			}
			return cusolverSparseHandle;
		}

		const cusparseHandle_t& CusparseHandle()
		{
			static bool hasBeenInitialised = false;
			static cusparseHandle_t cusparseHandle;
			if (!hasBeenInitialised)
			{
				cusparseCreate(&cusparseHandle);
				hasBeenInitialised = true;
			}
			return cusparseHandle;
		}

		const cusparseMatDescr_t& CsrMatrixDescription()
		{
			static bool hasBeenInitialised = false;
			static cusparseMatDescr_t descr;
			if (!hasBeenInitialised)
			{
				cusparseCreateMatDescr(&descr);
				cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL);
				cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO);
				hasBeenInitialised = true;
			}
			return descr;
		}
}	 // namespace la::routines::cuda::detail
