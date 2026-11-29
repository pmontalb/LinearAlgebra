
#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"
#include "Dense/Enums/MatrixOperation.h"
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
		static_assert(IsHostObject<decltype(x)>);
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
				return kernel::PluFactor(A, P);
#else
			return kernel::PluFactor(A, P);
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
				return kernel::PluSolve<OpM>(B, A, P);
#else
			return kernel::PluSolve<OpM>(B, A, P);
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
				return kernel::CholeskyFactor(A);
#else
			return kernel::CholeskyFactor(A);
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
				return kernel::CholeskySolve(B, A);
#else
			return kernel::CholeskySolve(B, A);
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
			{
				kernel::QrFactor(A, tau);
				return true;
			}
#else
			kernel::QrFactor(A, tau);
			return true;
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
			{
				kernel::QrSolve<OpM>(B, A, tau);
				return true;
			}
#else
			kernel::QrSolve<OpM>(B, A, tau);
			return true;
#endif
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] LA_ALWAYS_INLINE bool LeastSquareSolve(IsMatrix auto&& B, IsMatrix auto&& A) noexcept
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
				return kernel::QrLeastSquareSolve<OpM>(B, A);
#else
			return kernel::QrLeastSquareSolve<OpM>(B, A);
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
			{
				kernel::SvdFactor(A, sigma, U, VT);
				return true;
			}
#else
			kernel::SvdFactor(A, sigma, U, VT);
			return true;
#endif
		}

		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, const IsVector auto& sigma, const IsMatrix auto& U, const IsMatrix auto& VT) noexcept
		{
			static_assert(IsHostObject<decltype(B)> && IsHostObject<decltype(sigma)> && IsHostObject<decltype(U)> && IsHostObject<decltype(VT)>);
			using MatT = std::decay_t<decltype(U)>;
			using RealT = typename MatT::ScalarType;
			const std::size_t m = U.Rows();
			const std::size_t k = sigma.Size();
			const std::size_t n = VT.Cols();
			assert(B.Rows() >= (std::max)(m, n));
			const RealT threshold = std::numeric_limits<RealT>::epsilon() * sigma[0];
			Vector<RealT, MatT::ProviderValue> coeffs(k);

			for (std::size_t col = 0; col < B.Cols(); ++col)
			{
				for (std::size_t i = 0; i < k; ++i)
				{
					if (sigma[i] > threshold)
					{
						RealT dot = RealT { 0 };
						for (std::size_t r = 0; r < m; ++r)
							dot += U(r, i) * B(r, col);
						coeffs[i] = dot / sigma[i];
					}
					else
						coeffs[i] = RealT { 0 };
				}
				for (std::size_t r = 0; r < n; ++r)
				{
					RealT sum = RealT { 0 };
					for (std::size_t i = 0; i < k; ++i)
						sum += VT(i, r) * coeffs[i];
					B(r, col) = sum;
				}
			}
			return true;
		}

		[[nodiscard]] LA_ALWAYS_INLINE bool LeastSquareSolve(IsMatrix auto&& B, IsMatrix auto&& A, IsVector auto&& sigma,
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
				(void)kernel::SvdLeastSquareSolve(B, A, sigma, singularValueTolerance);
				return true;
			}
#else
			(void)kernel::SvdLeastSquareSolve(B, A, sigma, singularValueTolerance);
			return true;
#endif
		}
	}	 // namespace svd
}	 // namespace la::host::lapacke
