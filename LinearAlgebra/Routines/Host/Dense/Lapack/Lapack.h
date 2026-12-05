#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include "Utilities/Config.h"

#ifdef LA_USE_OPENBLAS
	#include <cblas.h>
	#include <lapacke.h>
#endif

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace la::routines::host
{
	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool LuFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, int* const __restrict pivot) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(pivot != nullptr);
		LA_ASSUME(nRows > 0);

#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		if constexpr ((std::is_same_v<RealT, float> || std::is_same_v<RealT, double>) && std::is_same_v<int, lapack_int>)
		{
			const auto n = static_cast<lapack_int>(nRows);
			const auto ld = static_cast<lapack_int>(ldA);
			const lapack_int info = [&]() noexcept
			{
				if constexpr (std::is_same_v<RealT, double>)
					return LAPACKE_dgetrf(LAPACK_COL_MAJOR, n, n, A, ld, pivot);
				else
					return LAPACKE_sgetrf(LAPACK_COL_MAJOR, n, n, A, ld, pivot);
			}();
			return info == 0;
		}
#endif
		for (std::size_t k = 0; k < nRows; ++k)
		{
			std::size_t piv = k;
			RealT maxAbs = std::abs(A[k + k * ldA]);
			for (std::size_t i = k + 1; i < nRows; ++i)
			{
				const RealT v = std::abs(A[i + k * ldA]);
				if (v > maxAbs)
				{
					maxAbs = v;
					piv = i;
				}
			}

			pivot[k] = static_cast<int>(piv + 1);
			if (la::IsEqual(maxAbs, RealT { 0 }))
				return false;

			if (piv != k)
			{
				for (std::size_t j = 0; j < nRows; ++j)
					std::swap(A[k + j * ldA], A[piv + j * ldA]);
			}

			const RealT invDiag = RealT { 1 } / A[k + k * ldA];
			for (std::size_t i = k + 1; i < nRows; ++i)
			{
				A[i + k * ldA] *= invDiag;
				const RealT mult = A[i + k * ldA];
				for (std::size_t j = k + 1; j < nRows; ++j)
					A[i + j * ldA] -= mult * A[k + j * ldA];
			}
		}
		return true;
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool LuSolve(const RealT* const __restrict luFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
												const std::size_t nColsRhs, const std::size_t ldRhs, const int* const __restrict pivot, const MatrixOperation opA) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(luFactorization != nullptr);
		LA_ASSUME(rhs != nullptr);
		LA_ASSUME(pivot != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nColsRhs > 0);

#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		if constexpr ((std::is_same_v<RealT, float> || std::is_same_v<RealT, double>) && std::is_same_v<int, lapack_int>)
		{
			const char trans = (opA == MatrixOperation::None) ? 'N' : 'T';
			const auto n = static_cast<lapack_int>(nRows);
			const auto nrhs = static_cast<lapack_int>(nColsRhs);
			const auto lda = static_cast<lapack_int>(ldA);
			const auto ldb = static_cast<lapack_int>(ldRhs);
			const lapack_int info = [&]() noexcept
			{
				if constexpr (std::is_same_v<RealT, double>)
					return LAPACKE_dgetrs(LAPACK_COL_MAJOR, trans, n, nrhs, luFactorization, lda, pivot, rhs, ldb);
				else
					return LAPACKE_sgetrs(LAPACK_COL_MAJOR, trans, n, nrhs, luFactorization, lda, pivot, rhs, ldb);
			}();
			return info == 0;
		}
#endif
		if (opA == MatrixOperation::None)
		{
			for (std::size_t j = 0; j < nColsRhs; ++j)
			{
				RealT* const col = rhs + j * ldRhs;
				for (std::size_t k = 0; k < nRows; ++k)
				{
					const auto piv = static_cast<std::size_t>(pivot[k] - 1);
					if (piv != k)
						std::swap(col[k], col[piv]);
				}
				for (std::size_t i = 1; i < nRows; ++i)
				{
					RealT sum = col[i];
					for (std::size_t k = 0; k < i; ++k)
						sum -= luFactorization[i + k * ldA] * col[k];
					col[i] = sum;
				}
				for (std::size_t ii = nRows; ii > 0; --ii)
				{
					const std::size_t i = ii - 1;
					RealT sum = col[i];
					for (std::size_t k = i + 1; k < nRows; ++k)
						sum -= luFactorization[i + k * ldA] * col[k];
					col[i] = sum / luFactorization[i + i * ldA];
				}
			}
		}
		else
		{
			for (std::size_t j = 0; j < nColsRhs; ++j)
			{
				RealT* const col = rhs + j * ldRhs;
				for (std::size_t i = 0; i < nRows; ++i)
				{
					RealT sum = col[i];
					for (std::size_t k = 0; k < i; ++k)
						sum -= luFactorization[k + i * ldA] * col[k];
					col[i] = sum / luFactorization[i + i * ldA];
				}
				for (std::size_t ii = nRows; ii > 0; --ii)
				{
					const std::size_t i = ii - 1;
					RealT sum = col[i];
					for (std::size_t k = i + 1; k < nRows; ++k)
						sum -= luFactorization[k + i * ldA] * col[k];
					col[i] = sum;
				}
				for (std::size_t kk = nRows; kk > 0; --kk)
				{
					const std::size_t k = kk - 1;
					const auto piv = static_cast<std::size_t>(pivot[k] - 1);
					if (piv != k)
						std::swap(col[k], col[piv]);
				}
			}
		}
		return true;
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool QrFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict tau) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(tau != nullptr);
		LA_ASSUME(nRows > 0);

#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		if constexpr (std::is_same_v<RealT, float> || std::is_same_v<RealT, double>)
		{
			const auto n = static_cast<lapack_int>(nRows);
			const auto ld = static_cast<lapack_int>(ldA);
			const lapack_int info = [&]() noexcept
			{
				if constexpr (std::is_same_v<RealT, double>)
					return LAPACKE_dgeqrf(LAPACK_COL_MAJOR, n, n, A, ld, tau);
				else
					return LAPACKE_sgeqrf(LAPACK_COL_MAJOR, n, n, A, ld, tau);
			}();
			return info == 0;
		}
#endif
		for (std::size_t k = 0; k < nRows; ++k)
		{
			RealT normSq { 0 };
			for (std::size_t i = k + 1; i < nRows; ++i)
				normSq += A[i + k * ldA] * A[i + k * ldA];

			const RealT alpha = A[k + k * ldA];
			if (la::IsEqual(normSq, RealT { 0 }))
			{
				tau[k] = RealT { 0 };
				continue;
			}

			const RealT beta = -std::copysign(std::sqrt(alpha * alpha + normSq), alpha);
			tau[k] = (beta - alpha) / beta;
			const RealT invScale = RealT { 1 } / (alpha - beta);
			A[k + k * ldA] = beta;
			for (std::size_t i = k + 1; i < nRows; ++i)
				A[i + k * ldA] *= invScale;

			for (std::size_t j = k + 1; j < nRows; ++j)
			{
				RealT dot = A[k + j * ldA];
				for (std::size_t i = k + 1; i < nRows; ++i)
					dot += A[i + k * ldA] * A[i + j * ldA];
				const RealT factor = tau[k] * dot;
				A[k + j * ldA] -= factor;
				for (std::size_t i = k + 1; i < nRows; ++i)
					A[i + j * ldA] -= factor * A[i + k * ldA];
			}
		}
		return true;
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool QrSolve(const RealT* const __restrict qrFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
												const std::size_t nColsRhs, const std::size_t ldRhs, const RealT* const __restrict tau, const MatrixOperation opA) noexcept
	{
		static_assert(OnHost<DomainT>());
		LA_ASSUME(qrFactorization != nullptr);
		LA_ASSUME(rhs != nullptr);
		LA_ASSUME(tau != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nColsRhs > 0);

#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		if constexpr (std::is_same_v<RealT, float> || std::is_same_v<RealT, double>)
		{
			const auto n = static_cast<lapack_int>(nRows);
			const auto nrhs = static_cast<lapack_int>(nColsRhs);
			const auto lda = static_cast<lapack_int>(ldA);
			const auto ldb = static_cast<lapack_int>(ldRhs);
			if (opA == MatrixOperation::None)
			{
				const lapack_int info = [&]() noexcept
				{
					if constexpr (std::is_same_v<RealT, double>)
						return LAPACKE_dormqr(LAPACK_COL_MAJOR, 'L', 'T', n, nrhs, n, qrFactorization, lda, tau, rhs, ldb);
					else
						return LAPACKE_sormqr(LAPACK_COL_MAJOR, 'L', 'T', n, nrhs, n, qrFactorization, lda, tau, rhs, ldb);
				}();
				if (info != 0)
					return false;
				if constexpr (std::is_same_v<RealT, double>)
					cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n, nrhs, 1.0, qrFactorization, lda, rhs, ldb);
				else
					cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n, nrhs, 1.0f, qrFactorization, lda, rhs, ldb);
				return true;
			}
			else
			{
				if constexpr (std::is_same_v<RealT, double>)
					cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasTrans, CblasNonUnit, n, nrhs, 1.0, qrFactorization, lda, rhs, ldb);
				else
					cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasTrans, CblasNonUnit, n, nrhs, 1.0f, qrFactorization, lda, rhs, ldb);
				const lapack_int info = [&]() noexcept
				{
					if constexpr (std::is_same_v<RealT, double>)
						return LAPACKE_dormqr(LAPACK_COL_MAJOR, 'L', 'N', n, nrhs, n, qrFactorization, lda, tau, rhs, ldb);
					else
						return LAPACKE_sormqr(LAPACK_COL_MAJOR, 'L', 'N', n, nrhs, n, qrFactorization, lda, tau, rhs, ldb);
				}();
				return info == 0;
			}
		}
#endif
		if (ldA < nRows || ldRhs < nRows)
			return false;
		if (opA == MatrixOperation::None)
		{
			for (std::size_t k = 0; k < nRows; ++k)
			{
				if (la::IsEqual(tau[k], RealT { 0 }))
					continue;
				for (std::size_t j = 0; j < nColsRhs; ++j)
				{
					RealT* const col = rhs + j * ldRhs;
					RealT dot = col[k];
					for (std::size_t i = k + 1; i < nRows; ++i)
						dot += qrFactorization[i + k * ldA] * col[i];
					const RealT factor = tau[k] * dot;
					col[k] -= factor;
					for (std::size_t i = k + 1; i < nRows; ++i)
						col[i] -= factor * qrFactorization[i + k * ldA];
				}
			}
			for (std::size_t j = 0; j < nColsRhs; ++j)
			{
				RealT* const col = rhs + j * ldRhs;
				for (std::size_t ii = nRows; ii > 0; --ii)
				{
					const std::size_t i = ii - 1;
					RealT sum = col[i];
					for (std::size_t k = i + 1; k < nRows; ++k)
						sum -= qrFactorization[i + k * ldA] * col[k];
					col[i] = sum / qrFactorization[i + i * ldA];
				}
			}
		}
		else
		{
			for (std::size_t j = 0; j < nColsRhs; ++j)
			{
				RealT* const col = rhs + j * ldRhs;
				for (std::size_t i = 0; i < nRows; ++i)
				{
					RealT sum = col[i];
					for (std::size_t k = 0; k < i; ++k)
						sum -= qrFactorization[k + i * ldA] * col[k];
					col[i] = sum / qrFactorization[i + i * ldA];
				}
			}
			for (std::size_t kk = nRows; kk > 0; --kk)
			{
				const std::size_t k = kk - 1;
				if (la::IsEqual(tau[k], RealT { 0 }))
					continue;
				for (std::size_t j = 0; j < nColsRhs; ++j)
				{
					RealT* const col = rhs + j * ldRhs;
					RealT dot = col[k];
					for (std::size_t i = k + 1; i < nRows; ++i)
						dot += qrFactorization[i + k * ldA] * col[i];
					const RealT factor = tau[k] * dot;
					col[k] -= factor;
					for (std::size_t i = k + 1; i < nRows; ++i)
						col[i] -= factor * qrFactorization[i + k * ldA];
				}
			}
		}
		return true;
	}
}	 // namespace la::routines::host
