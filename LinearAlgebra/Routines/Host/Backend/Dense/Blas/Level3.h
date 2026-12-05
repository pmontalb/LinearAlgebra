
#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Dense/Blas/Level3.h"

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
		const auto n = (OpB == MatrixOperation::NoOp) ? B.Cols() : B.Rows();
		LA_ASSUME(kA == ((OpB == MatrixOperation::NoOp) ? B.Rows() : B.Cols()));
		LA_ASSUME(C.Rows() == m);
		LA_ASSUME(C.Cols() == n);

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
		kernel::Multiply<OpA, OpB>(C.Data(), A.Data(), B.Data(), m, n, kA, C.RowStride(), C.ColStride(), A.RowStride(), A.ColStride(), B.RowStride(), B.ColStride(), alpha, beta);
#endif
	}
}	 // namespace la::host::cblas
