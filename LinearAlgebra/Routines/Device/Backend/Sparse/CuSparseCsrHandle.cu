#include "CuSparseCsrHandle.h"
#include "Enums/MathDomain.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool AllocateCsrHandle(std::uintptr_t& csrHandle, const RealT* const __restrict values, const int* const __restrict colIndices,
										 const int* const __restrict rowPtr, const std::size_t nRows, const std::size_t nCols, const std::size_t nnz) noexcept
	{
		LA_ASSUME(values != nullptr);
		LA_ASSUME(colIndices != nullptr);
		LA_ASSUME(rowPtr != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		constexpr auto domain = DomainTypeTraits<RealT>::Domain;
		cusparseSpMatDescr_t sparseA;
		if (cusparseCreateCsr(&sparseA, static_cast<std::int64_t>(nRows), static_cast<std::int64_t>(nCols), static_cast<std::int64_t>(nnz), const_cast<int*>(rowPtr),
							  const_cast<int*>(colIndices), const_cast<RealT*>(values), cusparseIndexType_t::CUSPARSE_INDEX_32I, cusparseIndexType_t::CUSPARSE_INDEX_32I,
							  cusparseIndexBase_t::CUSPARSE_INDEX_BASE_ZERO, detail::CuSparseTraits<domain>::Type) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		csrHandle = reinterpret_cast<std::uintptr_t>(sparseA);
		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool FreeCsrHandle(std::uintptr_t& csrHandle) noexcept
	{
		if (cusparseDestroySpMat(reinterpret_cast<cusparseSpMatDescr_t>(csrHandle)) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		csrHandle = 0;
		return device::cuda::CheckForErrors();
	}

	template bool AllocateCsrHandle(std::uintptr_t&, const float* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t,
									const std::size_t, const std::size_t) noexcept;
	template bool AllocateCsrHandle(std::uintptr_t&, const double* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t,
									const std::size_t, const std::size_t) noexcept;

	template bool FreeCsrHandle<float>(std::uintptr_t&) noexcept;
	template bool FreeCsrHandle<double>(std::uintptr_t&) noexcept;
}	 // namespace la::routines::cuda
