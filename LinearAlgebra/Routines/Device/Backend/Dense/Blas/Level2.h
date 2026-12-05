#pragma once

#include "Dense/Enums/DiagonalType.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Dense/Enums/TriangularMatrixType.h"
#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool Dot(RealT* const __restrict y, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols, const std::size_t ldA,
						   const RealT* const __restrict x, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept;
	template<typename RealT>
	[[nodiscard]] bool TriangularSolve(RealT* const __restrict b, const RealT* const __restrict A, const std::size_t n, const std::size_t ldA, const std::size_t incB,
									   const TriangularMatrixType triType, const DiagonalType diagType, const MatrixOperation opA) noexcept;
	template<typename RealT>
	[[nodiscard]] bool BatchedDot(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const std::size_t strideB,
								  const RealT* const __restrict C, const std::size_t strideC, const std::size_t nRowsB, const std::size_t nColsB, const std::size_t nCubes,
								  const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept;

	extern template bool Dot(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float* const __restrict,
							 const MatrixOperation, const float, const float) noexcept;
	extern template bool Dot(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double* const __restrict,
							 const MatrixOperation, const double, const double) noexcept;

	extern template bool TriangularSolve(float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t,
										 const TriangularMatrixType, const DiagonalType, const MatrixOperation) noexcept;
	extern template bool TriangularSolve(double* const __restrict, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t,
										 const TriangularMatrixType, const DiagonalType, const MatrixOperation) noexcept;

	extern template bool BatchedDot(float* const __restrict, const std::size_t, const float* const __restrict, const std::size_t, const std::size_t, const float* const __restrict,
									const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const float, const float) noexcept;
	extern template bool BatchedDot(double* const __restrict, const std::size_t, const double* const __restrict, const std::size_t, const std::size_t,
									const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation,
									const double, const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool Dot(RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const RealT* const __restrict,
								  const MatrixOperation, const RealT, const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool TriangularSolve(RealT* const __restrict, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t,
											  const TriangularMatrixType, const DiagonalType, const MatrixOperation) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool BatchedDot(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t, const std::size_t,
										 const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation,
										 const RealT, const RealT) noexcept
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
	template<MatrixOperation OpM = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE void Dot(IsVector auto&& y, const IsMatrix auto& A, const IsVector auto& x, const typename std::remove_cvref_t<decltype(y)>::ScalarType alpha = 1,
							  const typename std::remove_cvref_t<decltype(y)>::ScalarType beta = 0) noexcept
	{
		using YType = std::remove_cvref_t<decltype(y)>;
		using MatT = std::remove_cvref_t<decltype(A)>;
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(YType::ProviderValue == MatT::ProviderValue);
		static_assert(YType::ProviderValue == XType::ProviderValue);
		static_assert(!IsHostObject<YType> && !IsHostObject<MatT> && !IsHostObject<XType>);
		if (A.Empty())
			return;
		LA_ASSUME(A.IsInnerContiguous());
		LA_ASSUME(y.IsContiguous());
		LA_ASSUME(x.IsContiguous());
		const auto colRows = (MatT::Layout == MatrixLayout::ColumnMajor) ? A.Rows() : A.Cols();
		const auto colCols = (MatT::Layout == MatrixLayout::ColumnMajor) ? A.Cols() : A.Rows();
		const auto effOp = (MatT::Layout == MatrixLayout::ColumnMajor) ? OpM : (OpM == MatrixOperation::None ? MatrixOperation::Transpose : MatrixOperation::None);
		if constexpr (YType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::Dot(y.Data(), A.Data(), colRows, colCols, A.LeadingDimension(), x.Data(), effOp, alpha, beta))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<YType::ProviderValue>();
	}

	template<TriangularMatrixType T, DiagonalType D, MatrixOperation OpM = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE void TriangularSolve(IsVector auto&& b, const IsMatrix auto& A) noexcept
	{
		using BType = std::remove_cvref_t<decltype(b)>;
		using MatT = std::remove_cvref_t<decltype(A)>;
		static_assert(BType::ProviderValue == MatT::ProviderValue);
		static_assert(!IsHostObject<BType> && !IsHostObject<MatT>);
		LA_ASSUME(A.Rows() == A.Cols());
		LA_ASSUME(b.Size() == A.Rows());
		if (A.Empty())
			return;
		LA_ASSUME(A.IsInnerContiguous());
		constexpr auto effTri = (MatT::Layout == MatrixLayout::ColumnMajor)
									? T
									: ((T == TriangularMatrixType::Upper) ? TriangularMatrixType::Lower : TriangularMatrixType::Upper);
		constexpr auto effOp = (MatT::Layout == MatrixLayout::ColumnMajor)
								   ? OpM
								   : ((OpM == MatrixOperation::None) ? MatrixOperation::Transpose : MatrixOperation::None);
		if constexpr (BType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::TriangularSolve(b.Data(), A.Data(), A.Rows(), A.LeadingDimension(), b.Stride(), effTri, D, effOp))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<BType::ProviderValue>();
	}

	template<MatrixOperation OpA = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE void BatchedDot(IsMatrix auto&& Y, const IsTensor auto& A, const IsMatrix auto& X, const typename std::remove_cvref_t<decltype(Y)>::ScalarType alpha = 1,
									 const typename std::remove_cvref_t<decltype(Y)>::ScalarType beta = 0) noexcept
	{
		using YType = std::remove_cvref_t<decltype(Y)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using XType = std::remove_cvref_t<decltype(X)>;
		static_assert(YType::ProviderValue == AType::ProviderValue);
		static_assert(YType::ProviderValue == XType::ProviderValue);
		static_assert(!IsHostObject<YType> && !IsHostObject<AType> && !IsHostObject<XType>);
		if (A.Empty())
			return;
		LA_ASSUME(Y.IsInnerContiguous());
		LA_ASSUME(A.StrideRow() == 1);
		LA_ASSUME(X.IsInnerContiguous());
		const auto strideA = (A.Slices() == 1) ? std::size_t { 0 } : A.StrideSlice();
		const auto strideX = (X.Cols() == 1) ? std::size_t { 0 } : X.LeadingDimension();
		if constexpr (YType::ProviderValue == Provider::cuBlas)
		{
			if (!la::routines::cuda::BatchedDot(Y.Data(), Y.LeadingDimension(), A.Data(), A.StrideCol(), strideA, X.Data(), strideX, A.Rows(), A.Cols(), A.Slices(), OpA, alpha,
												beta))
				std::abort();	 // LCOV_EXCL_LINE
		}
		else
			StaticAssertFail<YType::ProviderValue>();
	}
}	 // namespace la::device::cblas

#endif
