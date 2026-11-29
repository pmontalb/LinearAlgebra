
#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"
#include "Dense/Enums/DiagonalType.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Dense/Enums/TriangularMatrixType.h"
#include "Routines/Host/Kernels/Dense/Blas/Level2.h"
#include "Routines/Device/Dense/Blas/Level2.h"

#ifdef LA_USE_EIGEN
	#include "Routines/Host/Kernels/EigenMap.h"
#endif

#include <cassert>
#include <cstddef>
#include <type_traits>

namespace la::host::cblas
{
	template<MatrixOperation OpM = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE void Dot(IsVector auto&& y, const IsMatrix auto& A, const IsVector auto& x, const typename std::decay_t<decltype(y)>::ScalarType alpha = 1,
					const typename std::decay_t<decltype(y)>::ScalarType beta = 0) noexcept
	{
		static_assert(IsHostObject<decltype(y)> && IsHostObject<decltype(A)> && IsHostObject<decltype(x)>);
#ifdef LA_USE_EIGEN
		if constexpr (OpM == MatrixOperation::NoOp)
		{
			if (beta == 0)
				detail::EigenMap(y).noalias() = alpha * detail::EigenMap(A) * detail::EigenMap(x);
			else
				detail::EigenMap(y).noalias() = beta * detail::EigenMap(y) + alpha * detail::EigenMap(A) * detail::EigenMap(x);
		}
		else
		{
			if (beta == 0)
				detail::EigenMap(y).noalias() = alpha * detail::EigenMap(A).transpose() * detail::EigenMap(x);
			else
				detail::EigenMap(y).noalias() = beta * detail::EigenMap(y) + alpha * detail::EigenMap(A).transpose() * detail::EigenMap(x);
		}
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using MatT = std::decay_t<decltype(A)>;
		using RealT = typename MatT::ScalarType;
		if (!A.IsInnerContiguous())
		{
			kernel::Dot<OpM>(y, A, x, alpha, beta);
			return;
		}
		const CBLAS_ORDER order = IsRowWiseMatrix<MatT> ? CblasRowMajor : CblasColMajor;
		const CBLAS_TRANSPOSE trans = (OpM == MatrixOperation::Transpose) ? CblasTrans : CblasNoTrans;
		const int m = static_cast<int>(A.Rows());
		const int n = static_cast<int>(A.Cols());
		const int ld = static_cast<int>(A.LeadingDimension());
		const int incX = static_cast<int>(x.Stride());
		const int incY = static_cast<int>(y.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			cblas_dgemv(order, trans, m, n, alpha, A.Data(), ld, x.Data(), incX, beta, y.Data(), incY);
		else if constexpr (std::is_same_v<RealT, float>)
			cblas_sgemv(order, trans, m, n, alpha, A.Data(), ld, x.Data(), incX, beta, y.Data(), incY);
		else
			kernel::Dot<OpM>(y, A, x, alpha, beta);
#else
		kernel::Dot<OpM>(y, A, x, alpha, beta);
#endif
	}

	template<TriangularMatrixType T, DiagonalType D, MatrixOperation OpM = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE void TriangularSolve(IsVector auto&& b, const IsMatrix auto& A) noexcept
	{
		static_assert(IsHostObject<decltype(b)> && IsHostObject<decltype(A)>);
		assert(A.Rows() == A.Cols());
		assert(b.Size() == A.Rows());
#ifdef LA_USE_EIGEN
		constexpr unsigned int triMode = static_cast<unsigned int>(T == TriangularMatrixType::Upper ? Eigen::Upper : Eigen::Lower) |
										 (D == DiagonalType::Unit ? static_cast<unsigned int>(Eigen::UnitDiag) : 0u);
		if constexpr (OpM == MatrixOperation::Transpose)
			detail::EigenMap(A).transpose().template triangularView<triMode>().solveInPlace(detail::EigenMap(b));
		else
			detail::EigenMap(A).template triangularView<triMode>().solveInPlace(detail::EigenMap(b));
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using MatT = std::decay_t<decltype(A)>;
		using RealT = typename MatT::ScalarType;
		const CBLAS_ORDER order = IsRowWiseMatrix<MatT> ? CblasRowMajor : CblasColMajor;
		const CBLAS_UPLO uplo = (T == TriangularMatrixType::Upper) ? CblasUpper : CblasLower;
		const CBLAS_TRANSPOSE trans = (OpM == MatrixOperation::Transpose) ? CblasTrans : CblasNoTrans;
		const CBLAS_DIAG diag = (D == DiagonalType::Unit) ? CblasUnit : CblasNonUnit;
		const int n = static_cast<int>(A.Rows());
		const int ld = static_cast<int>(A.LeadingDimension());
		const int incB = static_cast<int>(b.Stride());
		if constexpr (std::is_same_v<RealT, double>)
			cblas_dtrsv(order, uplo, trans, diag, n, A.Data(), ld, b.Data(), incB);
		else if constexpr (std::is_same_v<RealT, float>)
			cblas_strsv(order, uplo, trans, diag, n, A.Data(), ld, b.Data(), incB);
#else
		assert(false && "TriangularSolve requires a CBLAS backend");
#endif
	}
}	 // namespace la::host::cblas

namespace la::device::cblas
{
	template<MatrixOperation OpM = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE void Dot(IsVector auto&& y, const IsMatrix auto& A, const IsVector auto& x, const typename std::remove_cvref_t<decltype(y)>::ScalarType alpha = 1,
					const typename std::remove_cvref_t<decltype(y)>::ScalarType beta = 0) noexcept
	{
		using YType = std::remove_cvref_t<decltype(y)>;
		using MatT = std::remove_cvref_t<decltype(A)>;
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(YType::IsMutable);
		static_assert(!IsHostObject<YType> && !IsHostObject<MatT> && !IsHostObject<XType>);
		static_assert(YType::ProviderValue == MatT::ProviderValue && YType::ProviderValue == XType::ProviderValue);
		if (A.Empty())
			return;
		assert(A.IsInnerContiguous() && y.IsContiguous() && x.IsContiguous());
		const std::size_t colRows = (MatT::Layout == MatrixLayout::ColumnMajor) ? A.Rows() : A.Cols();
		const std::size_t colCols = (MatT::Layout == MatrixLayout::ColumnMajor) ? A.Cols() : A.Rows();
		const auto effOp = (MatT::Layout == MatrixLayout::ColumnMajor) ? OpM : (OpM == MatrixOperation::None ? MatrixOperation::Transpose : MatrixOperation::None);
		la::routines::device::Dot<YType::ProviderValue>(y.Data(), A.Data(), colRows, colCols, A.LeadingDimension(), x.Data(), effOp, alpha, beta);
	}
}	 // namespace la::device::cblas
