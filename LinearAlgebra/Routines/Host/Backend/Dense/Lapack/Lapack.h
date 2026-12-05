
#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Dense/Matrix/Extent.h"
#include "Routines/Host/Kernels/Dense/Lapack/Lapack.h"

#ifdef LA_USE_EIGEN
	#include "Routines/Host/Kernels/EigenMap.h"
#endif

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace la::host::lapacke
{
	[[nodiscard]] LA_ALWAYS_INLINE auto InfinityNorm(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(IsHostObject<XType>);
		if constexpr (XType::StaticStride == 1)
			return kernel::InfinityNorm(x.Data(), x.Size());
		else if constexpr (XType::StaticStride != Dynamic)
			return kernel::InfinityNorm(x.Data(), x.Size(), x.Stride());
		else if (x.Stride() == 1)
			return kernel::InfinityNorm(x.Data(), x.Size());
		else
			return kernel::InfinityNorm(x.Data(), x.Size(), x.Stride());
	}

	namespace plu
	{
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(IsMatrix auto&& A, IsVector auto&& P) noexcept
		{
			static_assert(IsHostObject<decltype(A)> && IsHostObject<decltype(P)>);
#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
			using MatT = std::decay_t<decltype(A)>;
			using RealT = typename MatT::ScalarType;
			using PivT = typename std::decay_t<decltype(P)>::ScalarType;
			if constexpr ((std::is_same_v<RealT, double> || std::is_same_v<RealT, float>) && std::is_same_v<PivT, lapack_int>)
			{
				constexpr int layout = IsRowWiseMatrix<MatT> ? LAPACK_ROW_MAJOR : LAPACK_COL_MAJOR;
				const lapack_int m = static_cast<lapack_int>(A.Rows());
				const lapack_int n = static_cast<lapack_int>(A.Cols());
				const lapack_int lda = static_cast<lapack_int>(A.LeadingDimension());
				lapack_int info = 0;
				if constexpr (std::is_same_v<RealT, double>)
					info = LAPACKE_dgetrf(layout, m, n, A.Data(), lda, P.Data());
				else
					info = LAPACKE_sgetrf(layout, m, n, A.Data(), lda, P.Data());
				return info == 0;
			}
			else
				return kernel::plu::Factor(A.Data(), P.Data(), CommonRows(A), CommonLeadingDimension(A));
#else
			return kernel::plu::Factor(A.Data(), P.Data(), CommonRows(A), CommonLeadingDimension(A));
#endif
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, const IsMatrix auto& A, const IsVector auto& P) noexcept
		{
			static_assert(IsHostObject<decltype(B)> && IsHostObject<decltype(A)> && IsHostObject<decltype(P)>);
#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
			using MatT = std::decay_t<decltype(A)>;
			using RhsT = std::decay_t<decltype(B)>;
			using RealT = typename MatT::ScalarType;
			using PivT = typename std::decay_t<decltype(P)>::ScalarType;
			if constexpr (IsRowWiseMatrix<MatT> == IsRowWiseMatrix<RhsT> && (std::is_same_v<RealT, double> || std::is_same_v<RealT, float>) && std::is_same_v<PivT, lapack_int>)
			{
				constexpr int layout = IsRowWiseMatrix<MatT> ? LAPACK_ROW_MAJOR : LAPACK_COL_MAJOR;
				constexpr char trans = (OpM == MatrixOperation::Transpose) ? 'T' : 'N';
				const lapack_int n = static_cast<lapack_int>(A.Rows());
				const lapack_int nrhs = static_cast<lapack_int>(B.Cols());
				const lapack_int lda = static_cast<lapack_int>(A.LeadingDimension());
				const lapack_int ldb = static_cast<lapack_int>(B.LeadingDimension());
				lapack_int info = 0;
				if constexpr (std::is_same_v<RealT, double>)
					info = LAPACKE_dgetrs(layout, trans, n, nrhs, A.Data(), lda, P.Data(), B.Data(), ldb);
				else
					info = LAPACKE_sgetrs(layout, trans, n, nrhs, A.Data(), lda, P.Data(), B.Data(), ldb);
				return info == 0;
			}
			else
				return kernel::plu::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), P.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A),
																		   CommonLeadingDimension(B));
#else
			using MatT = std::decay_t<decltype(A)>;
			using RhsT = std::decay_t<decltype(B)>;
			return kernel::plu::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), P.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A),
																	   CommonLeadingDimension(B));
#endif
		}
	}	 // namespace plu

	namespace chol
	{
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(IsMatrix auto&& A) noexcept
		{
			static_assert(IsHostObject<decltype(A)>);
#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
			using MatT = std::decay_t<decltype(A)>;
			using RealT = typename MatT::ScalarType;
			if constexpr (std::is_same_v<RealT, double> || std::is_same_v<RealT, float>)
			{
				constexpr int layout = IsRowWiseMatrix<MatT> ? LAPACK_ROW_MAJOR : LAPACK_COL_MAJOR;
				const lapack_int n = static_cast<lapack_int>(A.Rows());
				const lapack_int lda = static_cast<lapack_int>(A.LeadingDimension());
				lapack_int info = 0;
				if constexpr (std::is_same_v<RealT, double>)
					info = LAPACKE_dpotrf(layout, 'L', n, A.Data(), lda);
				else
					info = LAPACKE_spotrf(layout, 'L', n, A.Data(), lda);
				return info == 0;
			}
			else
				return kernel::chol::Factor<MatT::Layout>(A.Data(), CommonRows(A), CommonLeadingDimension(A));
#else
			using MatT = std::decay_t<decltype(A)>;
			return kernel::chol::Factor<MatT::Layout>(A.Data(), CommonRows(A), CommonLeadingDimension(A));
#endif
		}

		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, const IsMatrix auto& A) noexcept
		{
			static_assert(IsHostObject<decltype(B)> && IsHostObject<decltype(A)>);
#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
			using MatT = std::decay_t<decltype(A)>;
			using RhsT = std::decay_t<decltype(B)>;
			using RealT = typename MatT::ScalarType;
			if constexpr (IsRowWiseMatrix<MatT> == IsRowWiseMatrix<RhsT> && (std::is_same_v<RealT, double> || std::is_same_v<RealT, float>))
			{
				constexpr int layout = IsRowWiseMatrix<MatT> ? LAPACK_ROW_MAJOR : LAPACK_COL_MAJOR;
				const lapack_int n = static_cast<lapack_int>(A.Rows());
				const lapack_int nrhs = static_cast<lapack_int>(B.Cols());
				const lapack_int lda = static_cast<lapack_int>(A.LeadingDimension());
				const lapack_int ldb = static_cast<lapack_int>(B.LeadingDimension());
				lapack_int info = 0;
				if constexpr (std::is_same_v<RealT, double>)
					info = LAPACKE_dpotrs(layout, 'L', n, nrhs, A.Data(), lda, B.Data(), ldb);
				else
					info = LAPACKE_spotrs(layout, 'L', n, nrhs, A.Data(), lda, B.Data(), ldb);
				return info == 0;
			}
			else
				return kernel::chol::Solve<MatT::Layout, RhsT::Layout>(B.Data(), A.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A), CommonLeadingDimension(B));
#else
			using MatT = std::decay_t<decltype(A)>;
			using RhsT = std::decay_t<decltype(B)>;
			return kernel::chol::Solve<MatT::Layout, RhsT::Layout>(B.Data(), A.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A), CommonLeadingDimension(B));
#endif
		}
	}	 // namespace chol

	namespace qr
	{
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(IsMatrix auto&& A, IsVector auto&& tau) noexcept
		{
			static_assert(IsHostObject<decltype(A)> && IsHostObject<decltype(tau)>);
#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
			using MatT = std::decay_t<decltype(A)>;
			using RealT = typename MatT::ScalarType;
			if constexpr (std::is_same_v<RealT, double> || std::is_same_v<RealT, float>)
			{
				constexpr int layout = IsRowWiseMatrix<MatT> ? LAPACK_ROW_MAJOR : LAPACK_COL_MAJOR;
				const lapack_int m = static_cast<lapack_int>(A.Rows());
				const lapack_int n = static_cast<lapack_int>(A.Cols());
				const lapack_int lda = static_cast<lapack_int>(A.LeadingDimension());
				lapack_int info = 0;
				if constexpr (std::is_same_v<RealT, double>)
					info = LAPACKE_dgeqrf(layout, m, n, A.Data(), lda, tau.Data());
				else
					info = LAPACKE_sgeqrf(layout, m, n, A.Data(), lda, tau.Data());
				return info == 0;
			}
			else
				return kernel::qr::Factor(A.Data(), tau.Data(), CommonRows(A), CommonLeadingDimension(A));
#else
			return kernel::qr::Factor(A.Data(), tau.Data(), CommonRows(A), CommonLeadingDimension(A));
#endif
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, const IsMatrix auto& A, const IsVector auto& tau) noexcept
		{
			static_assert(IsHostObject<decltype(B)> && IsHostObject<decltype(A)> && IsHostObject<decltype(tau)>);
#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
			using MatT = std::decay_t<decltype(A)>;
			using RhsT = std::decay_t<decltype(B)>;
			using RealT = typename MatT::ScalarType;
			if constexpr (IsRowWiseMatrix<MatT> == IsRowWiseMatrix<RhsT> && (std::is_same_v<RealT, double> || std::is_same_v<RealT, float>))
			{
				constexpr int layout = IsRowWiseMatrix<MatT> ? LAPACK_ROW_MAJOR : LAPACK_COL_MAJOR;
				const lapack_int m = static_cast<lapack_int>(A.Rows());
				const lapack_int n = static_cast<lapack_int>(A.Cols());
				const lapack_int k = static_cast<lapack_int>(tau.Size());
				const lapack_int nrhs = static_cast<lapack_int>(B.Cols());
				const lapack_int lda = static_cast<lapack_int>(A.LeadingDimension());
				const lapack_int ldb = static_cast<lapack_int>(B.LeadingDimension());
				lapack_int info = 0;
				if constexpr (OpM == MatrixOperation::NoOp)
				{
					if constexpr (std::is_same_v<RealT, double>)
					{
						info = LAPACKE_dormqr(layout, 'L', 'T', m, nrhs, k, A.Data(), lda, tau.Data(), B.Data(), ldb);
						if (info == 0)
							info = LAPACKE_dtrtrs(layout, 'U', 'N', 'N', n, nrhs, A.Data(), lda, B.Data(), ldb);
					}
					else
					{
						info = LAPACKE_sormqr(layout, 'L', 'T', m, nrhs, k, A.Data(), lda, tau.Data(), B.Data(), ldb);
						if (info == 0)
							info = LAPACKE_strtrs(layout, 'U', 'N', 'N', n, nrhs, A.Data(), lda, B.Data(), ldb);
					}
				}
				else
				{
					if constexpr (std::is_same_v<RealT, double>)
					{
						info = LAPACKE_dtrtrs(layout, 'U', 'T', 'N', n, nrhs, A.Data(), lda, B.Data(), ldb);
						if (info == 0)
							info = LAPACKE_dormqr(layout, 'L', 'N', m, nrhs, k, A.Data(), lda, tau.Data(), B.Data(), ldb);
					}
					else
					{
						info = LAPACKE_strtrs(layout, 'U', 'T', 'N', n, nrhs, A.Data(), lda, B.Data(), ldb);
						if (info == 0)
							info = LAPACKE_sormqr(layout, 'L', 'N', m, nrhs, k, A.Data(), lda, tau.Data(), B.Data(), ldb);
					}
				}
				return info == 0;
			}
			else
				return kernel::qr::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), tau.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A),
																		  CommonLeadingDimension(B));
#else
			using MatT = std::decay_t<decltype(A)>;
			using RhsT = std::decay_t<decltype(B)>;
			return kernel::qr::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), tau.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A),
																	  CommonLeadingDimension(B));
#endif
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, IsMatrix auto&& A) noexcept
		{
			static_assert(IsHostObject<decltype(B)> && IsHostObject<decltype(A)>);
#if defined(LA_USE_EIGEN)
			auto aMap = detail::EigenMap(A);
			auto bMap = detail::EigenMap(B);
			const auto n = (OpM == MatrixOperation::Transpose) ? A.Rows() : A.Cols();
			if constexpr (OpM == MatrixOperation::Transpose)
				bMap.topRows(static_cast<Eigen::Index>(n)) = aMap.transpose().colPivHouseholderQr().solve(bMap.topRows(static_cast<Eigen::Index>(A.Cols())));
			else
				bMap.topRows(static_cast<Eigen::Index>(n)) = aMap.colPivHouseholderQr().solve(bMap.topRows(static_cast<Eigen::Index>(A.Rows())));
			return true;
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
			using MatT = std::decay_t<decltype(A)>;
			using RhsT = std::decay_t<decltype(B)>;
			using RealT = typename MatT::ScalarType;
			if constexpr (IsRowWiseMatrix<MatT> == IsRowWiseMatrix<RhsT> && (std::is_same_v<RealT, double> || std::is_same_v<RealT, float>))
			{
				constexpr int layout = IsRowWiseMatrix<MatT> ? LAPACK_ROW_MAJOR : LAPACK_COL_MAJOR;
				constexpr char trans = (OpM == MatrixOperation::Transpose) ? 'T' : 'N';
				const lapack_int m = static_cast<lapack_int>(A.Rows());
				const lapack_int n = static_cast<lapack_int>(A.Cols());
				const lapack_int nrhs = static_cast<lapack_int>(B.Cols());
				const lapack_int lda = static_cast<lapack_int>(A.LeadingDimension());
				const lapack_int ldb = static_cast<lapack_int>(B.LeadingDimension());
				lapack_int info = 0;
				if constexpr (std::is_same_v<RealT, double>)
					info = LAPACKE_dgels(layout, trans, m, n, nrhs, A.Data(), lda, B.Data(), ldb);
				else
					info = LAPACKE_sgels(layout, trans, m, n, nrhs, A.Data(), lda, B.Data(), ldb);
				return info == 0;
			}
			else
				return kernel::qr::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), CommonRows(A), CommonCols(A), CommonCols(B), CommonLeadingDimension(A),
																		  CommonLeadingDimension(B));
#else
			using MatT = std::decay_t<decltype(A)>;
			using RhsT = std::decay_t<decltype(B)>;
			return kernel::qr::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), CommonRows(A), CommonCols(A), CommonCols(B), CommonLeadingDimension(A),
																	  CommonLeadingDimension(B));
#endif
		}
	}	 // namespace qr

	namespace svd
	{
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(IsMatrix auto&& A, IsVector auto&& sigma, IsMatrix auto&& U, IsMatrix auto&& VT) noexcept
		{
			static_assert(IsHostObject<decltype(A)> && IsHostObject<decltype(sigma)> && IsHostObject<decltype(U)> && IsHostObject<decltype(VT)>);
#if defined(LA_USE_EIGEN)
			using RealT = typename std::decay_t<decltype(A)>::ScalarType;
			Eigen::BDCSVD<Eigen::Matrix<RealT, Eigen::Dynamic, Eigen::Dynamic>, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(detail::EigenMap(A));
			detail::EigenMap(sigma) = svd.singularValues();
			detail::EigenMap(U) = svd.matrixU();
			detail::EigenMap(VT) = svd.matrixV().transpose();
			return true;
#elif defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
			using MatT = std::decay_t<decltype(A)>;
			using UT = std::decay_t<decltype(U)>;
			using VTT = std::decay_t<decltype(VT)>;
			using RealT = typename MatT::ScalarType;
			if constexpr (IsRowWiseMatrix<MatT> == IsRowWiseMatrix<UT> && IsRowWiseMatrix<MatT> == IsRowWiseMatrix<VTT> && (std::is_same_v<RealT, double> || std::is_same_v<RealT, float>))
			{
				constexpr int layout = IsRowWiseMatrix<MatT> ? LAPACK_ROW_MAJOR : LAPACK_COL_MAJOR;
				const lapack_int m = static_cast<lapack_int>(A.Rows());
				const lapack_int n = static_cast<lapack_int>(A.Cols());
				const lapack_int lda = static_cast<lapack_int>(A.LeadingDimension());
				const lapack_int ldu = static_cast<lapack_int>(U.LeadingDimension());
				const lapack_int ldvt = static_cast<lapack_int>(VT.LeadingDimension());
				lapack_int info = 0;
				if constexpr (std::is_same_v<RealT, double>)
					info = LAPACKE_dgesdd(layout, 'S', m, n, A.Data(), lda, sigma.Data(), U.Data(), ldu, VT.Data(), ldvt);
				else
					info = LAPACKE_sgesdd(layout, 'S', m, n, A.Data(), lda, sigma.Data(), U.Data(), ldu, VT.Data(), ldvt);
				return info == 0;
			}
			else
				return kernel::svd::Factor<MatT::Layout, UT::Layout, VTT::Layout>(A.Data(), sigma.Data(), U.Data(), VT.Data(), CommonRows(A), CommonCols(A),
																				  CommonLeadingDimension(A), CommonLeadingDimension(U), CommonLeadingDimension(VT));
#else
			using MatT = std::decay_t<decltype(A)>;
			using UT = std::decay_t<decltype(U)>;
			using VTT = std::decay_t<decltype(VT)>;
			return kernel::svd::Factor<MatT::Layout, UT::Layout, VTT::Layout>(A.Data(), sigma.Data(), U.Data(), VT.Data(), CommonRows(A), CommonCols(A),
																			  CommonLeadingDimension(A), CommonLeadingDimension(U), CommonLeadingDimension(VT));
#endif
		}

		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, const IsVector auto& sigma, const IsMatrix auto& U, const IsMatrix auto& VT) noexcept
		{
			static_assert(IsHostObject<decltype(B)> && IsHostObject<decltype(sigma)> && IsHostObject<decltype(U)> && IsHostObject<decltype(VT)>);
			using RhsT = std::decay_t<decltype(B)>;
			using UT = std::decay_t<decltype(U)>;
			using VTT = std::decay_t<decltype(VT)>;
			const auto m = CommonRows(U);
			const auto n = CommonCols(VT);
			LA_ASSUME(B.Rows() >= std::max(m, n));
			return kernel::svd::Solve<RhsT::Layout, UT::Layout, VTT::Layout>(B.Data(), sigma.Data(), U.Data(), VT.Data(), m, n, sigma.Size(), CommonCols(B),
																			 CommonLeadingDimension(B), CommonLeadingDimension(U), CommonLeadingDimension(VT));
		}

		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, IsMatrix auto&& A, IsVector auto&& sigma,
												  const typename std::decay_t<decltype(A)>::ScalarType singularValueTolerance = -1) noexcept
		{
			static_assert(IsHostObject<decltype(B)> && IsHostObject<decltype(A)> && IsHostObject<decltype(sigma)>);
#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
			using MatT = std::decay_t<decltype(A)>;
			using RhsT = std::decay_t<decltype(B)>;
			using RealT = typename MatT::ScalarType;
			if constexpr (IsRowWiseMatrix<MatT> == IsRowWiseMatrix<RhsT> && (std::is_same_v<RealT, double> || std::is_same_v<RealT, float>))
			{
				constexpr int layout = IsRowWiseMatrix<MatT> ? LAPACK_ROW_MAJOR : LAPACK_COL_MAJOR;
				const lapack_int m = static_cast<lapack_int>(A.Rows());
				const lapack_int n = static_cast<lapack_int>(A.Cols());
				const lapack_int nrhs = static_cast<lapack_int>(B.Cols());
				const lapack_int lda = static_cast<lapack_int>(A.LeadingDimension());
				const lapack_int ldb = static_cast<lapack_int>(B.LeadingDimension());
				lapack_int rank = 0;
				lapack_int info = 0;
				if constexpr (std::is_same_v<RealT, double>)
					info = LAPACKE_dgelsd(layout, m, n, nrhs, A.Data(), lda, B.Data(), ldb, sigma.Data(), singularValueTolerance, &rank);
				else
					info = LAPACKE_sgelsd(layout, m, n, nrhs, A.Data(), lda, B.Data(), ldb, sigma.Data(), singularValueTolerance, &rank);
				return info == 0;
			}
			else
			{
				(void)kernel::svd::Solve<MatT::Layout, RhsT::Layout>(B.Data(), A.Data(), sigma.Data(), CommonRows(A), CommonCols(A), CommonCols(B), CommonLeadingDimension(A),
																	 CommonLeadingDimension(B), singularValueTolerance);
				return true;
			}
#else
			using MatT = std::decay_t<decltype(A)>;
			using RhsT = std::decay_t<decltype(B)>;
			(void)kernel::svd::Solve<MatT::Layout, RhsT::Layout>(B.Data(), A.Data(), sigma.Data(), CommonRows(A), CommonCols(A), CommonCols(B), CommonLeadingDimension(A),
																 CommonLeadingDimension(B), singularValueTolerance);
			return true;
#endif
		}
	}	 // namespace svd
}	 // namespace la::host::lapacke
