#pragma once

#include "Routines/Host/Backend/Dense/Lapack/Lapack.h"
#include "../../Utilities/Concepts.h"
#include "../../Utilities/Config.h"
#include "../Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Dense/Lapack/Lapack.h"
#include "Routines/Device/Dense/Lapack/Lapack.h"

#include <cassert>

namespace la
{
	[[nodiscard]] inline auto InfinityNorm(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(IsHostObject<XType>, "InfinityNorm is currently supported on host vectors");
		return host::lapacke::InfinityNorm(x);
	}

	namespace plu
	{
		[[nodiscard]] inline bool Factor(IsMatrix auto&& A, IsVector auto&& P) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			using PivT = std::remove_cvref_t<decltype(P)>;
			static_assert(MatT::IsMutable);
			static_assert(PivT::IsMutable);
			static_assert(MatT::ProviderValue == PivT::ProviderValue);
			if constexpr (IsHostObject<MatT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				return host::kernel::PluFactor(A, P);
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::plu::Factor(A, P);
#else
				if constexpr (host::detail::overrideLapack)
				{
	#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
					if (std::min(A.Rows(), A.Cols()) > 64u)
						return host::lapacke::plu::Factor(A, P);
	#endif
					return host::kernel::PluFactor(A, P);
				}
				else
					return host::lapacke::plu::Factor(A, P);
#endif
			}
			else
			{
				assert(A.IsInnerContiguous() && P.IsContiguous());
				return la::routines::LuFactorization<MatT::ProviderValue>(A.Data(), A.Rows(), A.LeadingDimension(), P.Data());
			}
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, const IsMatrix auto& A, const IsVector auto& P) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			using PivT = std::remove_cvref_t<decltype(P)>;
			static_assert(RhsT::IsMutable);
			static_assert(RhsT::ProviderValue == MatT::ProviderValue && RhsT::ProviderValue == PivT::ProviderValue);
			if constexpr (IsHostObject<RhsT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				return host::kernel::PluSolve<OpM>(B, A, P);
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::plu::Solve<OpM>(B, A, P);
#else
				if constexpr (host::detail::overrideLapack)
					return host::kernel::PluSolve<OpM>(B, A, P);
				else
					return host::lapacke::plu::Solve<OpM>(B, A, P);
#endif
			}
			else
			{
				assert(A.IsInnerContiguous() && B.IsInnerContiguous() && P.IsContiguous());
				return la::routines::LuSolve<RhsT::ProviderValue>(A.Data(), A.Rows(), A.LeadingDimension(), B.Data(), B.Cols(), B.LeadingDimension(), P.Data(), OpM);
			}
		}
	}	 // namespace plu

	namespace chol
	{
		[[nodiscard]] inline bool Factor(IsMatrix auto&& A) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			static_assert(MatT::IsMutable);
			static_assert(IsHostObject<MatT>);
#if defined(LA_FORCE_KERNEL_SOLVERS)
			return host::kernel::CholeskyFactor(A);
#elif defined(LA_FORCE_BACKEND_SOLVERS)
			return host::lapacke::chol::Factor(A);
#else
			if constexpr (host::detail::overrideLapack)
			{
	#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
				if (A.Rows() > 128u)
					return host::lapacke::chol::Factor(A);
	#endif
				return host::kernel::CholeskyFactor(A);
			}
			else
				return host::lapacke::chol::Factor(A);
#endif
		}

		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, const IsMatrix auto& A) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			static_assert(RhsT::IsMutable);
			static_assert(IsHostObject<RhsT>);
#if defined(LA_FORCE_KERNEL_SOLVERS)
			return host::kernel::CholeskySolve(B, A);
#elif defined(LA_FORCE_BACKEND_SOLVERS)
			return host::lapacke::chol::Solve(B, A);
#else
			if constexpr (host::detail::overrideLapack)
				return host::kernel::CholeskySolve(B, A);
			else
				return host::lapacke::chol::Solve(B, A);
#endif
		}
	}	 // namespace chol

	namespace qr
	{
		[[nodiscard]] inline bool Factor(IsMatrix auto&& A, IsVector auto&& tau, std::uintptr_t& workPtr, std::size_t& workSize) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			using TauT = std::remove_cvref_t<decltype(tau)>;
			static_assert(MatT::IsMutable && TauT::IsMutable);
			static_assert(!IsHostObject<MatT> && MatT::ProviderValue == TauT::ProviderValue);
			assert(A.IsInnerContiguous() && tau.IsContiguous());
			return la::routines::QrFactorization<MatT::ProviderValue>(A.Data(), A.Rows(), A.LeadingDimension(), tau.Data(), workPtr, workSize);
		}

		[[nodiscard]] inline bool Factor(IsMatrix auto&& A, IsVector auto&& tau) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			using TauT = std::remove_cvref_t<decltype(tau)>;
			static_assert(MatT::IsMutable && TauT::IsMutable);
			static_assert(MatT::ProviderValue == TauT::ProviderValue);
			if constexpr (IsHostObject<MatT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				host::kernel::QrFactor(A, tau);
				return true;
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::qr::Factor(A, tau);
#else
				if constexpr (host::detail::overrideLapack)
				{
	#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
					if (std::min(A.Rows(), A.Cols()) > 64u)
						return host::lapacke::qr::Factor(A, tau);
	#endif
					host::kernel::QrFactor(A, tau);
					return true;
				}
				else
					return host::lapacke::qr::Factor(A, tau);
#endif
			}
			else
			{
				std::uintptr_t workPtr = 0x0;
				std::size_t workSize = 0;
				const bool ok = Factor(A, tau, workPtr, workSize);
				if (workPtr != 0x0)
				{
					// NOLINTNEXTLINE
					auto* ptr = reinterpret_cast<typename MatT::ScalarType*>(workPtr);
					la::routines::Free<MatT::ProviderValue>(ptr);
				}
				return ok;
			}
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, const IsMatrix auto& A, const IsVector auto& tau, std::uintptr_t& workPtr, std::size_t& workSize) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			using TauT = std::remove_cvref_t<decltype(tau)>;
			static_assert(RhsT::IsMutable);
			static_assert(!IsHostObject<RhsT> && RhsT::ProviderValue == MatT::ProviderValue && RhsT::ProviderValue == TauT::ProviderValue);
			assert(A.IsInnerContiguous() && B.IsInnerContiguous() && tau.IsContiguous());
			return la::routines::QrSolve<RhsT::ProviderValue>(A.Data(), A.Rows(), A.LeadingDimension(), B.Data(), B.Cols(), B.LeadingDimension(), tau.Data(), workPtr, workSize,
															  OpM);
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, const IsMatrix auto& A, const IsVector auto& tau) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			using TauT = std::remove_cvref_t<decltype(tau)>;
			static_assert(RhsT::IsMutable);
			static_assert(RhsT::ProviderValue == MatT::ProviderValue && RhsT::ProviderValue == TauT::ProviderValue);
			if constexpr (IsHostObject<RhsT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				host::kernel::QrSolve<OpM>(B, A, tau);
				return true;
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::qr::Solve<OpM>(B, A, tau);
#else
				if constexpr (host::detail::overrideLapack)
				{
					host::kernel::QrSolve<OpM>(B, A, tau);
					return true;
				}
				else
					return host::lapacke::qr::Solve<OpM>(B, A, tau);
#endif
			}
			else
			{
				std::uintptr_t workPtr = 0x0;
				std::size_t workSize = 0;
				const bool ok = Solve<OpM>(B, A, tau, workPtr, workSize);
				if (workPtr != 0x0)
				{
					// NOLINTNEXTLINE
					auto* ptr = reinterpret_cast<typename RhsT::ScalarType*>(workPtr);
					la::routines::Free<RhsT::ProviderValue>(ptr);
				}
				return ok;
			}
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] inline bool LeastSquareSolve(IsMatrix auto&& B, IsMatrix auto&& A) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			static_assert(MatT::IsMutable);
			static_assert(IsHostObject<MatT>);
#if defined(LA_FORCE_KERNEL_SOLVERS)
			return host::kernel::QrLeastSquareSolve<OpM>(B, A);
#elif defined(LA_FORCE_BACKEND_SOLVERS)
			return host::lapacke::qr::LeastSquareSolve<OpM>(B, A);
#else
			if constexpr (host::detail::overrideLapack)
				return host::kernel::QrLeastSquareSolve<OpM>(B, A);
			else
				return host::lapacke::qr::LeastSquareSolve<OpM>(B, A);
#endif
		}
	}	 // namespace qr

	namespace svd
	{
		[[nodiscard]] inline bool Factor(IsMatrix auto&& A, IsVector auto&& sigma, IsMatrix auto&& U, IsMatrix auto&& VT) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			static_assert(MatT::IsMutable);
			static_assert(IsHostObject<MatT>);
#if defined(LA_FORCE_KERNEL_SOLVERS)
			host::kernel::SvdFactor(A, sigma, U, VT);
			return true;
#elif defined(LA_FORCE_BACKEND_SOLVERS)
			return host::lapacke::svd::Factor(A, sigma, U, VT);
#else
			if constexpr (host::detail::overrideLapack)
			{
	#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
				if (std::min(A.Rows(), A.Cols()) > 256u)
					return host::lapacke::svd::Factor(A, sigma, U, VT);
	#endif
				host::kernel::SvdFactor(A, sigma, U, VT);
				return true;
			}
			else
				return host::lapacke::svd::Factor(A, sigma, U, VT);
#endif
		}

		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, const IsVector auto& sigma, const IsMatrix auto& U, const IsMatrix auto& VT) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			static_assert(RhsT::IsMutable);
			static_assert(IsHostObject<RhsT>);
			return host::lapacke::svd::Solve(B, sigma, U, VT);
		}

		[[nodiscard]] inline bool LeastSquareSolve(IsMatrix auto&& B, IsMatrix auto&& A, IsVector auto&& sigma,
												   const typename std::remove_cvref_t<decltype(A)>::ScalarType singularValueTolerance = -1) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			static_assert(MatT::IsMutable);
			static_assert(IsHostObject<MatT>);
			return host::lapacke::svd::LeastSquareSolve(B, A, sigma, singularValueTolerance);
		}
	}	 // namespace svd
}	 // namespace la
