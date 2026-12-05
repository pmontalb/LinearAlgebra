#include "Level1.h"
#include "Enums/MathDomain.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <cstdint>

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseAddEqual(RealT* const __restrict z, const std::size_t sizeZ, const RealT* const __restrict xValues, const int* const __restrict xIndices,
									  const std::size_t nnz, const RealT alpha) noexcept
	{
		LA_ASSUME(z != nullptr);
		LA_ASSUME(xValues != nullptr);
		LA_ASSUME(xIndices != nullptr);
		LA_ASSUME(sizeZ > 0);
		LA_ASSUME(nnz > 0);
		const auto& cuSparseHandle = detail::CusparseHandle();
		constexpr auto domain = DomainTypeTraits<RealT>::Domain;

		cusparseSpVecDescr_t xDescr;
		cusparseCreateSpVec(&xDescr, static_cast<std::int64_t>(sizeZ), static_cast<std::int64_t>(nnz), const_cast<int*>(xIndices), const_cast<RealT*>(xValues),
							cusparseIndexType_t::CUSPARSE_INDEX_32I, cusparseIndexBase_t::CUSPARSE_INDEX_BASE_ZERO, detail::CuSparseTraits<domain>::Type);

		cusparseDnVecDescr_t zDescr;
		cusparseCreateDnVec(&zDescr, static_cast<std::int64_t>(sizeZ), z, detail::CuSparseTraits<domain>::Type);

		static constexpr auto beta = RealT(1);
		if (cusparseAxpby(cuSparseHandle, &alpha, xDescr, &beta, zDescr) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		cusparseDestroySpVec(xDescr);
		cusparseDestroyDnVec(zDescr);

		device::cuda::Synchronize();
		return device::cuda::CheckForErrors();
	}

	template bool SparseAddEqual(float* const __restrict, const std::size_t, const float* const __restrict, const int* const __restrict, const std::size_t, const float) noexcept;
	template bool SparseAddEqual(double* const __restrict, const std::size_t, const double* const __restrict, const int* const __restrict, const std::size_t,
								 const double) noexcept;
}	 // namespace la::routines::cuda
