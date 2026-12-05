#include "Level3.h"
#include "Enums/MathDomain.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"
#include "Routines/Device/Cuda/MemoryManager.h"

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::uintptr_t csrHandle,
									  const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC, const std::size_t ldC, std::uintptr_t& workPtr,
									  std::size_t& workSize, const bool preprocess, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRowsA > 0);
		LA_ASSUME(nColsA > 0);
		LA_ASSUME(nRowsC > 0);
		LA_ASSUME(nColsC > 0);
		const auto& cuSparseHandle = detail::CusparseHandle();
		constexpr auto domain = DomainTypeTraits<RealT>::Domain;

		cusparseDnMatDescr_t aDescr;
		cusparseCreateDnMat(&aDescr, static_cast<std::int64_t>(nRowsA), static_cast<std::int64_t>(nColsA), static_cast<std::int64_t>(ldA), A,
							detail::CuSparseTraits<domain>::Type, cusparseOrder_t::CUSPARSE_ORDER_COL);

		cusparseDnMatDescr_t cDescr;
		cusparseCreateDnMat(&cDescr, static_cast<std::int64_t>(nRowsC), static_cast<std::int64_t>(nColsC), static_cast<std::int64_t>(ldC), const_cast<RealT*>(C),
							detail::CuSparseTraits<domain>::Type, cusparseOrder_t::CUSPARSE_ORDER_COL);

		static constexpr auto noTranspose = cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE;
		static constexpr auto multAlgo = cusparseSpMMAlg_t::CUSPARSE_SPMM_CSR_ALG1;

		if (workSize == 0)
		{
			cusparseSpMM_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(csrHandle), cDescr,
									&beta, aDescr, detail::CuSparseTraits<domain>::Type, multAlgo, &workSize);
			if (workSize > 0)
			{
				void* ptr = nullptr;
				if (!Alloc(ptr, workSize))
					return false;
				workPtr = reinterpret_cast<std::uintptr_t>(ptr);
			}
		}

#ifndef NDEBUG
		std::size_t bufferSize;
		cusparseSpMM_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(csrHandle), cDescr, &beta,
								aDescr, detail::CuSparseTraits<domain>::Type, multAlgo, &bufferSize);
		LA_ASSUME(bufferSize == workSize);
#endif

		if (preprocess)
		{
			cusparseSpMM_preprocess(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(csrHandle), cDescr,
									&beta, aDescr, detail::CuSparseTraits<domain>::Type, multAlgo, reinterpret_cast<void*>(workPtr));
		}

		if (cusparseSpMM(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(csrHandle), cDescr, &beta, aDescr,
						 detail::CuSparseTraits<domain>::Type, multAlgo, reinterpret_cast<void*>(workPtr)) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		cusparseDestroyDnMat(aDescr);
		cusparseDestroyDnMat(cDescr);

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool BatchedSparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::size_t nCubes,
											 const std::uintptr_t csrHandle, const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC,
											 const std::size_t ldC, const std::size_t nCubesC, std::uintptr_t& workPtr, std::size_t& workSize, const bool preprocess,
											 const std::size_t strideRowsB, const std::size_t strideValuesB, const std::size_t strideC, const MatrixOperation opB,
											 const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRowsA > 0);
		LA_ASSUME(nColsA > 0);
		LA_ASSUME(nCubes > 0);
		LA_ASSUME(nRowsC > 0);
		LA_ASSUME(nColsC > 0);
		const auto& cuSparseHandle = detail::CusparseHandle();
		constexpr auto domain = DomainTypeTraits<RealT>::Domain;

		cusparseDnMatDescr_t aDescr;
		cusparseCreateDnMat(&aDescr, static_cast<std::int64_t>(nRowsA), static_cast<std::int64_t>(nColsA), static_cast<std::int64_t>(ldA), A,
							detail::CuSparseTraits<domain>::Type, cusparseOrder_t::CUSPARSE_ORDER_COL);
		cusparseDnMatSetStridedBatch(aDescr, static_cast<int>(nCubes), static_cast<std::int64_t>(ldA * nColsA));

		cusparseDnMatDescr_t cDescr;
		cusparseCreateDnMat(&cDescr, static_cast<std::int64_t>(nRowsC), static_cast<std::int64_t>(nColsC), static_cast<std::int64_t>(ldC), const_cast<RealT*>(C),
							detail::CuSparseTraits<domain>::Type, cusparseOrder_t::CUSPARSE_ORDER_COL);
		cusparseDnMatSetStridedBatch(cDescr, static_cast<int>(nCubesC), static_cast<std::int64_t>(strideC));

		static constexpr auto noTranspose = cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE;
		static constexpr auto multAlgo = cusparseSpMMAlg_t::CUSPARSE_SPMM_CSR_ALG1;

		cusparseCsrSetStridedBatch(reinterpret_cast<cusparseSpMatDescr_t>(csrHandle), static_cast<int>(nCubes), static_cast<std::int64_t>(strideRowsB),
								   static_cast<std::int64_t>(strideValuesB));

		if (workSize == 0)
		{
			cusparseSpMM_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(csrHandle), cDescr,
									&beta, aDescr, detail::CuSparseTraits<domain>::Type, multAlgo, &workSize);
			if (workSize > 0)
			{
				void* ptr = nullptr;
				if (!Alloc(ptr, workSize))
					return false;
				workPtr = reinterpret_cast<std::uintptr_t>(ptr);
			}
		}

#ifndef NDEBUG
		std::size_t bufferSize;
		cusparseSpMM_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(csrHandle), cDescr, &beta,
								aDescr, detail::CuSparseTraits<domain>::Type, multAlgo, &bufferSize);
		LA_ASSUME(bufferSize == workSize);
#endif

		if (preprocess)
		{
			cusparseSpMM_preprocess(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(csrHandle), cDescr,
									&beta, aDescr, detail::CuSparseTraits<domain>::Type, multAlgo, reinterpret_cast<void*>(workPtr));
		}

		if (cusparseSpMM(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(csrHandle), cDescr, &beta, aDescr,
						 detail::CuSparseTraits<domain>::Type, multAlgo, reinterpret_cast<void*>(workPtr)) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		cusparseDestroyDnMat(aDescr);
		cusparseDestroyDnMat(cDescr);

		return device::cuda::CheckForErrors();
	}

	template bool SparseMultiply(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t, const float* const __restrict,
								 const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&, std::size_t&, const bool, const MatrixOperation, const float,
								 const float) noexcept;
	template bool SparseMultiply(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t, const double* const __restrict,
								 const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&, std::size_t&, const bool, const MatrixOperation, const double,
								 const double) noexcept;

	template bool BatchedSparseMultiply(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t,
										const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&, std::size_t&,
										const bool, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const float, const float) noexcept;
	template bool BatchedSparseMultiply(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t,
										const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&, std::size_t&,
										const bool, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const double, const double) noexcept;
}	 // namespace la::routines::cuda
