#pragma once

#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"
#include "Utilities/Assert.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level2.h"
#include "Utilities/Compare.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <vector>

namespace la::host::kernel
{
	template<std::floating_point RealT>
	struct IterativeSolverResult
	{
		bool converged = false;
		std::size_t iterations = 0;
		RealT relativeResidual = RealT { 0 };
	};

	namespace detail
	{
		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE std::vector<RealT> ExtractInverseDiagonal(const RealT* const __restrict values, const int* const __restrict colIdx,
																	   const int* const __restrict rowPtr, const std::size_t n)
		{
			std::vector<RealT> invDiag(n, RealT { 1 });
			for (std::size_t r = 0; r < n; ++r)
			{
				const auto begin = static_cast<std::size_t>(rowPtr[r]);
				const auto end = static_cast<std::size_t>(rowPtr[r + 1]);
				for (std::size_t k = begin; k < end; ++k)
				{
					if (static_cast<std::size_t>(colIdx[k]) == r)
					{
						const RealT d = values[k];
						if (!la::IsEqual(d, RealT { 0 }))
							invDiag[r] = RealT { 1 } / d;
						break;
					}
				}
			}
			return invDiag;
		}

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void ApplyDiagonal(RealT* const __restrict out, const RealT* const __restrict invDiag, const RealT* const __restrict in, const std::size_t n) noexcept
		{
			if (n > 0)
				HadamardProduct<VectorOperation::Set>(out, invDiag, in, n);
		}

		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE RealT ApplyDiagonalAndDot(RealT* const __restrict z, const RealT* const __restrict invDiag, const RealT* const __restrict r,
																 const std::size_t n) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			using PackT = simd::Pack<RealT, lanes>;
			PackT acc = PackT::Zero();
			std::size_t i = 0;
			for (; i + lanes <= n; i += lanes)
			{
				const PackT vR = simd::LoadUnaligned<RealT>(r + i);
				const PackT vZ = simd::LoadUnaligned<RealT>(invDiag + i) * vR;
				simd::StoreUnaligned(z + i, vZ);
				acc = simd::Fma(vR, vZ, acc);
			}
			RealT dot = simd::HorizontalSum(acc);
			for (; i < n; ++i)
			{
				const RealT zi = invDiag[i] * r[i];
				z[i] = zi;
				dot += r[i] * zi;
			}
			return dot;
		}
	}	 // namespace detail

	// ------------------------------------------------------------------------
	// Preconditioned Conjugate Gradient (Jacobi) for SPD CSR systems A * x = b
	// ------------------------------------------------------------------------

	template<std::floating_point RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool JacobiFactor(RealT* const __restrict invDiag, const RealT* const __restrict values, const int* const __restrict colIdx,
										   const int* const __restrict rowPtr, const std::size_t n) noexcept
	{
		for (std::size_t r = 0; r < n; ++r)
		{
			invDiag[r] = RealT { 1 };
			const auto begin = static_cast<std::size_t>(rowPtr[r]);
			const auto end = static_cast<std::size_t>(rowPtr[r + 1]);
			for (std::size_t k = begin; k < end; ++k)
			{
				if (static_cast<std::size_t>(colIdx[k]) == r)
				{
					const RealT d = values[k];
					if (!la::IsEqual(d, RealT { 0 }))
						invDiag[r] = RealT { 1 } / d;
					break;
				}
			}
		}
		return true;
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline IterativeSolverResult<RealT> ConjugateGradient(RealT* const __restrict x, const RealT* const __restrict values, const int* const __restrict colIdx,
																		const int* const __restrict rowPtr, const std::size_t n, const RealT* const __restrict b,
																		const RealT* const __restrict invDiag, const std::size_t maxIterations = 0,
																		const RealT tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon()))
	{
		IterativeSolverResult<RealT> result {};
		if (n == 0)
		{
			result.converged = true;
			return result;
		}

		const std::size_t maxIters = maxIterations == 0 ? n * 2 : maxIterations;
		const RealT bNorm = EuclideanNorm(b, n);
		if (la::IsEqual(bNorm, RealT { 0 }))
		{
			host::kernel::Zero(x, n);
			result.converged = true;
			return result;
		}

		std::vector<RealT> r(n);
		std::vector<RealT> z(n);
		std::vector<RealT> p(n);
		std::vector<RealT> Ap(n);

		// r = b - A * x
		CsrSpMv(Ap.data(), values, colIdx, rowPtr, n, n, x, MatrixOperation::None, RealT { 1 }, RealT { 0 });
		for (std::size_t i = 0; i < n; ++i)
			r[i] = b[i] - Ap[i];

		RealT relRes = EuclideanNorm(r.data(), n) / bNorm;
		if (relRes <= tolerance)
		{
			result.converged = true;
			result.relativeResidual = relRes;
			return result;
		}

		RealT rzOld = detail::ApplyDiagonalAndDot(z.data(), invDiag, r.data(), n);
		p = z;

		for (std::size_t iter = 1; iter <= maxIters; ++iter)
		{
			CsrSpMv(Ap.data(), values, colIdx, rowPtr, n, n, p.data(), MatrixOperation::None, RealT { 1 }, RealT { 0 });
			const RealT pAp = Dot(p.data(), Ap.data(), n);
			if (la::IsEqual(pAp, RealT { 0 }))
			{
				result.iterations = iter;
				result.relativeResidual = relRes;
				return result;
			}

			const RealT alpha = rzOld / pAp;
			ScaledMultiplyAddEqual(x, p.data(), alpha, n);
			ScaledMultiplyAddEqual(r.data(), Ap.data(), -alpha, n);

			relRes = EuclideanNorm(r.data(), n) / bNorm;
			result.iterations = iter;
			result.relativeResidual = relRes;
			if (relRes <= tolerance)
			{
				result.converged = true;
				return result;
			}

			const RealT rzNew = detail::ApplyDiagonalAndDot(z.data(), invDiag, r.data(), n);
			if (la::IsEqual(rzOld, RealT { 0 }))
				return result;

			const RealT beta = rzNew / rzOld;
			for (std::size_t i = 0; i < n; ++i)
				p[i] = z[i] + beta * p[i];
			rzOld = rzNew;
		}

		return result;
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline IterativeSolverResult<RealT> ConjugateGradient(RealT* const __restrict x, const RealT* const __restrict values, const int* const __restrict colIdx,
																		const int* const __restrict rowPtr, const std::size_t n, const RealT* const __restrict b,
																		const std::size_t maxIterations = 0,
																		const RealT tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon()))
	{
		if (n == 0)
			return { true, 0, RealT { 0 } };
		const auto invDiag = detail::ExtractInverseDiagonal(values, colIdx, rowPtr, n);
		return ConjugateGradient(x, values, colIdx, rowPtr, n, b, invDiag.data(), maxIterations, tolerance);
	}

	// ------------------------------------------------------------------------
	// Preconditioned BiCGSTAB (Jacobi) for general non-symmetric CSR A * x = b
	// ------------------------------------------------------------------------

	template<std::floating_point RealT>
	[[nodiscard]] inline IterativeSolverResult<RealT> BiCgStab(RealT* const __restrict x, const RealT* const __restrict values, const int* const __restrict colIdx,
															   const int* const __restrict rowPtr, const std::size_t n, const RealT* const __restrict b,
															   const RealT* const __restrict invDiag, const std::size_t maxIterations = 0,
															   const RealT tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon()))
	{
		IterativeSolverResult<RealT> result {};
		if (n == 0)
		{
			result.converged = true;
			return result;
		}

		const std::size_t maxIters = maxIterations == 0 ? n * 2 : maxIterations;
		const RealT bNorm = EuclideanNorm(b, n);
		if (la::IsEqual(bNorm, RealT { 0 }))
		{
			host::kernel::Zero(x, n);
			result.converged = true;
			return result;
		}

		std::vector<RealT> r(n);
		std::vector<RealT> rHat(n);
		std::vector<RealT> p(n, RealT { 0 });
		std::vector<RealT> v(n, RealT { 0 });
		std::vector<RealT> y(n);
		std::vector<RealT> s(n);
		std::vector<RealT> z(n);
		std::vector<RealT> t(n);

		// r = b - A * x
		CsrSpMv(v.data(), values, colIdx, rowPtr, n, n, x, MatrixOperation::None, RealT { 1 }, RealT { 0 });
		for (std::size_t i = 0; i < n; ++i)
			r[i] = b[i] - v[i];

		RealT relRes = EuclideanNorm(r.data(), n) / bNorm;
		if (relRes <= tolerance)
		{
			result.converged = true;
			result.relativeResidual = relRes;
			return result;
		}

		rHat = r;
		RealT rhoPrev = RealT { 1 };
		RealT alpha = RealT { 1 };
		RealT omega = RealT { 1 };
		host::kernel::Zero(v.data(), n);

		for (std::size_t iter = 1; iter <= maxIters; ++iter)
		{
			const RealT rho = Dot(rHat.data(), r.data(), n);
			if (la::IsEqual(rho, RealT { 0 }))
			{
				result.iterations = iter;
				result.relativeResidual = relRes;
				return result;
			}

			if (iter == 1)
			{
				p = r;
			}
			else
			{
				const RealT beta = (rho / rhoPrev) * (alpha / omega);
				for (std::size_t i = 0; i < n; ++i)
					p[i] = r[i] + beta * (p[i] - omega * v[i]);
			}

			detail::ApplyDiagonal(y.data(), invDiag, p.data(), n);
			CsrSpMv(v.data(), values, colIdx, rowPtr, n, n, y.data(), MatrixOperation::None, RealT { 1 }, RealT { 0 });

			const RealT rHatV = Dot(rHat.data(), v.data(), n);
			if (la::IsEqual(rHatV, RealT { 0 }))
			{
				result.iterations = iter;
				result.relativeResidual = relRes;
				return result;
			}

			alpha = rho / rHatV;
			for (std::size_t i = 0; i < n; ++i)
				s[i] = r[i] - alpha * v[i];

			const RealT sRelRes = EuclideanNorm(s.data(), n) / bNorm;
			if (sRelRes <= tolerance)
			{
				ScaledMultiplyAddEqual(x, y.data(), alpha, n);
				result.converged = true;
				result.iterations = iter;
				result.relativeResidual = sRelRes;
				return result;
			}

			detail::ApplyDiagonal(z.data(), invDiag, s.data(), n);
			CsrSpMv(t.data(), values, colIdx, rowPtr, n, n, z.data(), MatrixOperation::None, RealT { 1 }, RealT { 0 });

			const RealT tt = Dot(t.data(), t.data(), n);
			if (la::IsEqual(tt, RealT { 0 }))
			{
				ScaledMultiplyAddEqual(x, y.data(), alpha, n);
				result.iterations = iter;
				result.relativeResidual = sRelRes;
				return result;
			}

			omega = Dot(t.data(), s.data(), n) / tt;
			for (std::size_t i = 0; i < n; ++i)
			{
				x[i] += alpha * y[i] + omega * z[i];
				r[i] = s[i] - omega * t[i];
			}

			relRes = EuclideanNorm(r.data(), n) / bNorm;
			result.iterations = iter;
			result.relativeResidual = relRes;
			if (relRes <= tolerance)
			{
				result.converged = true;
				return result;
			}
			if (la::IsEqual(omega, RealT { 0 }))
				return result;

			rhoPrev = rho;
		}

		return result;
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline IterativeSolverResult<RealT> BiCgStab(RealT* const __restrict x, const RealT* const __restrict values, const int* const __restrict colIdx,
															   const int* const __restrict rowPtr, const std::size_t n, const RealT* const __restrict b,
															   const std::size_t maxIterations = 0,
															   const RealT tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon()))
	{
		if (n == 0)
			return { true, 0, RealT { 0 } };
		const auto invDiag = detail::ExtractInverseDiagonal(values, colIdx, rowPtr, n);
		return BiCgStab(x, values, colIdx, rowPtr, n, b, invDiag.data(), maxIterations, tolerance);
	}

	namespace cg
	{
		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(RealT* const __restrict invDiag, const RealT* const __restrict values, const int* const __restrict colIdx,
												   const int* const __restrict rowPtr, const std::size_t n) noexcept
		{
			return JacobiFactor(invDiag, values, colIdx, rowPtr, n);
		}

		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE IterativeSolverResult<RealT> Solve(RealT* const __restrict x, const RealT* const __restrict values, const int* const __restrict colIdx,
																		  const int* const __restrict rowPtr, const std::size_t n, const RealT* const __restrict b,
																		  const RealT* const __restrict invDiag, const std::size_t maxIterations = 0,
																		  const RealT tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon()))
		{
			return ConjugateGradient(x, values, colIdx, rowPtr, n, b, invDiag, maxIterations, tolerance);
		}

		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE IterativeSolverResult<RealT> Solve(RealT* const __restrict x, const RealT* const __restrict values, const int* const __restrict colIdx,
																		  const int* const __restrict rowPtr, const std::size_t n, const RealT* const __restrict b,
																		  const std::size_t maxIterations = 0,
																		  const RealT tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon()))
		{
			return ConjugateGradient(x, values, colIdx, rowPtr, n, b, maxIterations, tolerance);
		}
	}	 // namespace cg

	namespace bicgstab
	{
		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(RealT* const __restrict invDiag, const RealT* const __restrict values, const int* const __restrict colIdx,
												   const int* const __restrict rowPtr, const std::size_t n) noexcept
		{
			return JacobiFactor(invDiag, values, colIdx, rowPtr, n);
		}

		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE IterativeSolverResult<RealT> Solve(RealT* const __restrict x, const RealT* const __restrict values, const int* const __restrict colIdx,
																		  const int* const __restrict rowPtr, const std::size_t n, const RealT* const __restrict b,
																		  const RealT* const __restrict invDiag, const std::size_t maxIterations = 0,
																		  const RealT tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon()))
		{
			return BiCgStab(x, values, colIdx, rowPtr, n, b, invDiag, maxIterations, tolerance);
		}

		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE IterativeSolverResult<RealT> Solve(RealT* const __restrict x, const RealT* const __restrict values, const int* const __restrict colIdx,
																		  const int* const __restrict rowPtr, const std::size_t n, const RealT* const __restrict b,
																		  const std::size_t maxIterations = 0,
																		  const RealT tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon()))
		{
			return BiCgStab(x, values, colIdx, rowPtr, n, b, maxIterations, tolerance);
		}
	}	 // namespace bicgstab
}	 // namespace la::host::kernel
