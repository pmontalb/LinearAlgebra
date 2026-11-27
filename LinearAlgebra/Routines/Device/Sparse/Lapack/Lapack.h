#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/Provider.h"
#include "Routines/Device/Backend/Sparse/Lapack/Lapack.h"
#include "Routines/Device/Backend/Sparse/Lapack/TridiagonalSolver.h"
#include "Routines/Device/Kernels/Sparse/Lapack/TridiagonalSolver.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace la::routines::device
{
#define LA_INVOKE_DEVICE_SPARSE_LAPACK(FUNCTION, ...)                                                                                                                                                  \
	if constexpr (ProviderT == Provider::cuBlas)                                                                                                                                                       \
	{                                                                                                                                                                                                  \
		if (!la::routines::cuda::FUNCTION(__VA_ARGS__))                                                                                                                                                \
			std::abort();                                                                                                                                                                              \
	}                                                                                                                                                                                                  \
	else                                                                                                                                                                                               \
		StaticAssertFail<ProviderT>()

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void ThomasAlgorithm(RealT* const __restrict out, const std::size_t ldOut, const RealT* const __restrict lower, const RealT* const __restrict diag,
										  const RealT* const __restrict upper, const RealT* const __restrict rhs, const std::size_t ldRhs, RealT* const __restrict workBuffer,
										  const std::size_t nRows, const std::size_t nCols, const MatrixOperation opB) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(out != nullptr && lower != nullptr && diag != nullptr && upper != nullptr && rhs != nullptr && workBuffer != nullptr && nRows >= 3 && nCols > 0);
		LA_INVOKE_DEVICE_SPARSE_LAPACK(ThomasAlgorithm, out, ldOut, lower, diag, upper, rhs, ldRhs, workBuffer, nRows, nCols, opB);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void BatchedTridiagonalSolver(RealT* const __restrict out, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
												   const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
												   std::uintptr_t& workPtr, std::size_t& workSize, const MatrixOperation opB) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(out != nullptr && lower != nullptr && diag != nullptr && upper != nullptr && nRows >= 3 && nCols > 0);
		LA_INVOKE_DEVICE_SPARSE_LAPACK(BatchedTridiagonalSolver, out, nRows, nCols, ldOut, lower, diag, upper, workPtr, workSize, opB);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool SparseQrSolve(const RealT* const __restrict values, const int* const __restrict colIndices, const int* const __restrict rowPtr,
													  const std::size_t nRows, const std::size_t nnz, const RealT* const __restrict b, const std::size_t nCols,
													  const std::size_t ldB, RealT* const __restrict x, const std::size_t ldX) noexcept
	{
		static_assert(OnDevice<ProviderT>());
		LA_ASSUME(values != nullptr && colIndices != nullptr && rowPtr != nullptr && b != nullptr && x != nullptr && nRows > 0 && nCols > 0);
		if constexpr (ProviderT == Provider::cuBlas)
			return la::routines::cuda::SparseQrSolve(values, colIndices, rowPtr, nRows, nnz, b, nCols, ldB, x, ldX);
		else
			StaticAssertFail<ProviderT>();
	}

#undef LA_INVOKE_DEVICE_SPARSE_LAPACK
}	 // namespace la::routines::device
