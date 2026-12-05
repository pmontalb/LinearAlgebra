#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SubMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const RealT* const __restrict C,
								   const std::size_t ldC, const std::size_t m, const std::size_t kDim, const std::size_t n, const MatrixOperation opB, const MatrixOperation opC,
								   const RealT alpha, const RealT beta) noexcept;
	template<typename RealT>
	[[nodiscard]] bool BatchedMultiply(RealT* const __restrict A, const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict B, const std::size_t ldB,
									   const std::size_t strideB, const RealT* const __restrict C, const std::size_t ldC, const std::size_t strideC, const std::size_t m,
									   const std::size_t n, const std::size_t kDim, const std::size_t nCubes, const MatrixOperation opB, const MatrixOperation opC,
									   const RealT alpha, const RealT beta) noexcept;

	extern template bool SubMultiply(float* const __restrict, const std::size_t, const float* const __restrict, const std::size_t, const float* const __restrict,
									 const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const MatrixOperation, const float,
									 const float) noexcept;
	extern template bool SubMultiply(double* const __restrict, const std::size_t, const double* const __restrict, const std::size_t, const double* const __restrict,
									 const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const MatrixOperation, const double,
									 const double) noexcept;

	extern template bool BatchedMultiply(float* const __restrict, const std::size_t, const std::size_t, const float* const __restrict, const std::size_t, const std::size_t,
										 const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										 const std::size_t, const MatrixOperation, const MatrixOperation, const float, const float) noexcept;
	extern template bool BatchedMultiply(double* const __restrict, const std::size_t, const std::size_t, const double* const __restrict, const std::size_t, const std::size_t,
										 const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										 const std::size_t, const MatrixOperation, const MatrixOperation, const double, const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool SubMultiply(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t, const RealT* const __restrict,
										  const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const MatrixOperation, const RealT,
										  const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool BatchedMultiply(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict, const std::size_t, const std::size_t,
											  const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
											  const std::size_t, const MatrixOperation, const MatrixOperation, const RealT, const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
}	 // namespace la::routines::cuda

#endif

#ifndef __CUDACC__

#include "Dense/Enums/MatrixLayout.h"
#include "Enums/Provider.h"
#include "Utilities/Concepts.h"

#include <cstdlib>
#include <type_traits>

namespace la::device::cblas
{
	template<MatrixOperation OpA = MatrixOperation::NoOp, MatrixOperation OpB = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE void Multiply(IsMatrix auto&& C, const IsMatrix auto& A, const IsMatrix auto& B, const typename std::remove_cvref_t<decltype(C)>::ScalarType alpha = 1,
								   const typename std::remove_cvref_t<decltype(C)>::ScalarType beta = 0) noexcept
	{
		using CType = std::remove_cvref_t<decltype(C)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(B)>;
		static_assert(CType::ProviderValue == AType::ProviderValue);
		static_assert(CType::ProviderValue == BType::ProviderValue);
		static_assert(!IsHostObject<CType> && !IsHostObject<AType> && !IsHostObject<BType>);
		if (C.Empty() || A.Empty() || B.Empty())
			return;
		LA_ASSUME(C.IsInnerContiguous());
		LA_ASSUME(A.IsInnerContiguous());
		LA_ASSUME(B.IsInnerContiguous());
		const auto m = (OpA == MatrixOperation::None) ? A.Rows() : A.Cols();
		const auto k = (OpA == MatrixOperation::None) ? A.Cols() : A.Rows();
		const auto n = (OpB == MatrixOperation::None) ? B.Cols() : B.Rows();
		const auto flip = [](const MatrixOperation op) constexpr noexcept
		{
			return (op == MatrixOperation::None) ? MatrixOperation::Transpose : MatrixOperation::None;
		};
		if constexpr (CType::ProviderValue == Provider::cuBlas)
		{
			if constexpr (CType::Layout == MatrixLayout::ColumnMajor)
			{
				const auto effOpA = (AType::Layout == MatrixLayout::ColumnMajor) ? OpA : flip(OpA);
				const auto effOpB = (BType::Layout == MatrixLayout::ColumnMajor) ? OpB : flip(OpB);
				if (!la::routines::cuda::SubMultiply(C.Data(), C.LeadingDimension(), A.Data(), A.LeadingDimension(), B.Data(), B.LeadingDimension(), m, k, n, effOpA, effOpB, alpha,
													 beta))
					std::abort();	 // LCOV_EXCL_LINE
			}
			else
			{
				const auto effOpA = (BType::Layout == MatrixLayout::RowMajor) ? OpB : flip(OpB);
				const auto effOpB = (AType::Layout == MatrixLayout::RowMajor) ? OpA : flip(OpA);
				if (!la::routines::cuda::SubMultiply(C.Data(), C.LeadingDimension(), B.Data(), B.LeadingDimension(), A.Data(), A.LeadingDimension(), n, k, m, effOpA, effOpB, alpha,
													 beta))
					std::abort();	 // LCOV_EXCL_LINE
			}
		}
		else
			StaticAssertFail<CType::ProviderValue>();
	}

	template<MatrixOperation OpA = MatrixOperation::NoOp, MatrixOperation OpB = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE void BatchedMultiply(IsTensor auto&& C, const IsTensor auto& A, const IsTensor auto& B, const typename std::remove_cvref_t<decltype(C)>::ScalarType alpha = 1,
										  const typename std::remove_cvref_t<decltype(C)>::ScalarType beta = 0) noexcept
	{
		using CType = std::remove_cvref_t<decltype(C)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(B)>;
		static_assert(CType::ProviderValue == AType::ProviderValue);
		static_assert(CType::ProviderValue == BType::ProviderValue);
		static_assert(!IsHostObject<CType> && !IsHostObject<AType> && !IsHostObject<BType>);
		if (C.Empty() || A.Empty() || B.Empty())
			return;
		LA_ASSUME(C.StrideRow() == 1);
		LA_ASSUME(A.StrideRow() == 1);
		LA_ASSUME(B.StrideRow() == 1);
		const auto k = (OpA == MatrixOperation::None) ? A.Cols() : A.Rows();
		const auto strideA = (A.Slices() == 1) ? std::size_t { 0 } : A.StrideSlice();
		const auto strideB = (B.Slices() == 1) ? std::size_t { 0 } : B.StrideSlice();
		if constexpr (CType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::BatchedMultiply(C.Data(), C.StrideCol(), C.StrideSlice(), A.Data(), A.StrideCol(), strideA, B.Data(), B.StrideCol(), strideB, C.Rows(),
													 C.Cols(), k, C.Slices(), OpA, OpB, alpha, beta))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<CType::ProviderValue>();
	}
}	 // namespace la::device::cblas

#endif
