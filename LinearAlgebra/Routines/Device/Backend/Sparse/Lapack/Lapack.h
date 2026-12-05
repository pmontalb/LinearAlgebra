#pragma once

#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseQrSolve(const RealT* const __restrict values, const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRows,
									 const std::size_t nnz, const RealT* const __restrict b, const std::size_t nCols, const std::size_t ldB, RealT* const __restrict x,
									 const std::size_t ldX) noexcept;

	extern template bool SparseQrSolve(const float* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t,
									   const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t) noexcept;
	extern template bool SparseQrSolve(const double* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t,
									   const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool SparseQrSolve(const RealT* const __restrict, const int* const __restrict, const int* const __restrict, const std::size_t, const std::size_t,
											const RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict, const std::size_t) noexcept
	{
		LA_FAIL();
		return false;
	}
}	 // namespace la::routines::cuda

#endif

#ifndef __CUDACC__

#include "Enums/Provider.h"
#include "Utilities/Concepts.h"

#include <type_traits>

namespace la::device::lapacke::sparse
{
	[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsVector auto&& x, const SparseMatrixExpression auto& A, const IsVector auto& b) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(b)>;
		static_assert(XType::ProviderValue == AType::ProviderValue);
		static_assert(XType::ProviderValue == BType::ProviderValue);
		static_assert(!IsHostObject<XType> && !IsHostObject<AType> && !IsHostObject<BType>);
		LA_ASSUME(A.Rows() == A.Cols());
		LA_ASSUME(x.Size() == A.Cols());
		LA_ASSUME(b.Size() == A.Rows());
		LA_ASSUME(x.IsContiguous());
		LA_ASSUME(b.IsContiguous());
		if constexpr (XType::ProviderValue == Provider::cuBlas)
			return la::routines::cuda::SparseQrSolve(A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), A.NonZeroes(), b.Data(), 1, b.Size(),
													 x.Data(), x.Size());
		else
			StaticAssertFail<XType::ProviderValue>();
	}
}	 // namespace la::device::lapacke::sparse

#endif
