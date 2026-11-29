
#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Dense/Blas/Level3.h"
#include "Routines/Device/Dense/Blas/Level3.h"

#ifdef LA_USE_EIGEN
	#include "Routines/Host/Kernels/EigenMap.h"
#endif

#include <cassert>
#include <cstddef>
#include <type_traits>

namespace la::host::cblas
{
	template<MatrixOperation OpA = MatrixOperation::NoOp, MatrixOperation OpB = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE void Multiply(IsMatrix auto&& C, const IsMatrix auto& A, const IsMatrix auto& B, const typename std::decay_t<decltype(C)>::ScalarType alpha = 1,
						 const typename std::decay_t<decltype(C)>::ScalarType beta = 0) noexcept
	{
		static_assert(IsHostObject<decltype(C)> && IsHostObject<decltype(A)> && IsHostObject<decltype(B)>);
		const std::size_t m = (OpA == MatrixOperation::NoOp) ? A.Rows() : A.Cols();
		const std::size_t kA = (OpA == MatrixOperation::NoOp) ? A.Cols() : A.Rows();
		const std::size_t n = (OpB == MatrixOperation::NoOp) ? B.Cols() : B.Rows();
		assert(kA == ((OpB == MatrixOperation::NoOp) ? B.Rows() : B.Cols()));
		assert(C.Rows() == m);
		assert(C.Cols() == n);

		if (m == 0 || n == 0 || kA == 0)
			return;

#ifdef LA_USE_EIGEN
		auto cMap = detail::EigenMap(C);
		auto aMap = detail::EigenMap(A);
		auto bMap = detail::EigenMap(B);
		if constexpr (OpA == MatrixOperation::NoOp && OpB == MatrixOperation::NoOp)
		{
			if (beta == 0)
				cMap.noalias() = alpha * aMap * bMap;
			else
				cMap.noalias() = beta * cMap + alpha * aMap * bMap;
		}
		else if constexpr (OpA == MatrixOperation::Transpose && OpB == MatrixOperation::NoOp)
		{
			if (beta == 0)
				cMap.noalias() = alpha * aMap.transpose() * bMap;
			else
				cMap.noalias() = beta * cMap + alpha * aMap.transpose() * bMap;
		}
		else if constexpr (OpA == MatrixOperation::NoOp && OpB == MatrixOperation::Transpose)
		{
			if (beta == 0)
				cMap.noalias() = alpha * aMap * bMap.transpose();
			else
				cMap.noalias() = beta * cMap + alpha * aMap * bMap.transpose();
		}
		else
		{
			if (beta == 0)
				cMap.noalias() = alpha * aMap.transpose() * bMap.transpose();
			else
				cMap.noalias() = beta * cMap + alpha * aMap.transpose() * bMap.transpose();
		}
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		using MatAT = std::decay_t<decltype(A)>;
		using MatBT = std::decay_t<decltype(B)>;
		using MatCT = std::decay_t<decltype(C)>;
		using RealT = typename MatCT::ScalarType;

		constexpr bool cRowMajor = IsRowWiseMatrix<MatCT>;
		constexpr bool aRowMajor = IsRowWiseMatrix<MatAT>;
		constexpr bool bRowMajor = IsRowWiseMatrix<MatBT>;
		const CBLAS_ORDER order = cRowMajor ? CblasRowMajor : CblasColMajor;

		const auto flip = [](const MatrixOperation op) noexcept { return (op == MatrixOperation::Transpose) ? MatrixOperation::NoOp : MatrixOperation::Transpose; };
		const MatrixOperation effOpA = (aRowMajor == cRowMajor) ? OpA : flip(OpA);
		const MatrixOperation effOpB = (bRowMajor == cRowMajor) ? OpB : flip(OpB);
		const CBLAS_TRANSPOSE cblasOpA = (effOpA == MatrixOperation::Transpose) ? CblasTrans : CblasNoTrans;
		const CBLAS_TRANSPOSE cblasOpB = (effOpB == MatrixOperation::Transpose) ? CblasTrans : CblasNoTrans;

		const int ldA = static_cast<int>(A.LeadingDimension());
		const int ldB = static_cast<int>(B.LeadingDimension());
		const int ldC = static_cast<int>(C.LeadingDimension());
		if constexpr (std::is_same_v<RealT, double>)
			cblas_dgemm(order, cblasOpA, cblasOpB, static_cast<int>(m), static_cast<int>(n), static_cast<int>(kA), alpha, A.Data(), ldA, B.Data(), ldB, beta, C.Data(), ldC);
		else if constexpr (std::is_same_v<RealT, float>)
			cblas_sgemm(order, cblasOpA, cblasOpB, static_cast<int>(m), static_cast<int>(n), static_cast<int>(kA), alpha, A.Data(), ldA, B.Data(), ldB, beta, C.Data(), ldC);
#else
		kernel::Multiply<OpA, OpB>(C, A, B, alpha, beta);
#endif
	}
}	 // namespace la::host::cblas

namespace la::device::cblas
{
	template<MatrixOperation OpA = MatrixOperation::NoOp, MatrixOperation OpB = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE void Multiply(IsMatrix auto&& C, const IsMatrix auto& A, const IsMatrix auto& B, const typename std::remove_cvref_t<decltype(C)>::ScalarType alpha = 1,
						 const typename std::remove_cvref_t<decltype(C)>::ScalarType beta = 0) noexcept
	{
		using CType = std::remove_cvref_t<decltype(C)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(B)>;
		static_assert(CType::IsMutable);
		static_assert(!IsHostObject<CType> && !IsHostObject<AType> && !IsHostObject<BType>);
		static_assert(CType::ProviderValue == AType::ProviderValue && CType::ProviderValue == BType::ProviderValue);
		if (C.Empty() || A.Empty() || B.Empty())
			return;
		assert(C.IsInnerContiguous() && A.IsInnerContiguous() && B.IsInnerContiguous());
		const std::size_t m = (OpA == MatrixOperation::None) ? A.Rows() : A.Cols();
		const std::size_t k = (OpA == MatrixOperation::None) ? A.Cols() : A.Rows();
		const std::size_t n = (OpB == MatrixOperation::None) ? B.Cols() : B.Rows();
		const auto flip = [](const MatrixOperation op) constexpr noexcept
		{
			return (op == MatrixOperation::None) ? MatrixOperation::Transpose : MatrixOperation::None;
		};
		if constexpr (CType::Layout == MatrixLayout::ColumnMajor)
		{
			const auto effOpA = (AType::Layout == MatrixLayout::ColumnMajor) ? OpA : flip(OpA);
			const auto effOpB = (BType::Layout == MatrixLayout::ColumnMajor) ? OpB : flip(OpB);
			la::routines::device::SubMultiply<CType::ProviderValue>(C.Data(), C.LeadingDimension(), A.Data(), A.LeadingDimension(), B.Data(), B.LeadingDimension(), m, k, n, effOpA,
																	effOpB, alpha, beta);
		}
		else
		{
			const auto effOpA = (BType::Layout == MatrixLayout::RowMajor) ? OpB : flip(OpB);
			const auto effOpB = (AType::Layout == MatrixLayout::RowMajor) ? OpA : flip(OpA);
			la::routines::device::SubMultiply<CType::ProviderValue>(C.Data(), C.LeadingDimension(), B.Data(), B.LeadingDimension(), A.Data(), A.LeadingDimension(), n, k, m, effOpA,
																	effOpB, alpha, beta);
		}
	}
}	 // namespace la::device::cblas
