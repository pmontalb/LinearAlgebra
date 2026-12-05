#include "Lapack.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"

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
		const auto& handle = detail::CusolverSparseHandle();
		const auto& description = detail::CsrMatrixDescription();
		static constexpr auto metisReordering = 3;
		int singularity = 0;
		for (std::size_t j = 0; j < nCols; ++j)
		{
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
		}

		return device::cuda::CheckForErrors();
	}

	template bool SparseQrSolve(const float* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t,
								const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t) noexcept;
	template bool SparseQrSolve(const double* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t,
								const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t) noexcept;
}	 // namespace la::routines::cuda
