#pragma once

#include "Routines/Host/Backend/Dense/Lapack/Lapack.h"
#include "Routines/Host/Kernels/Dense/Lapack/Lapack.h"

#include "Routines/Device/Backend/Dense/Lapack/Lapack.h"

#include "Dense/Enums/MatrixOperation.h"
#include "Dense/Matrix/Extent.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/Config.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace la
{
	[[nodiscard]] inline auto InfinityNorm(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;

		if constexpr (IsHostObject<XType>)
			return host::lapacke::InfinityNorm(x);
		else
			return device::lapacke::InfinityNorm(x);
	}

	namespace plu
	{
		[[nodiscard]] inline bool Factor(IsMatrix auto&& A, IsVector auto&& P) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			using PivT = std::remove_cvref_t<decltype(P)>;
			static_assert(MatT::ProviderValue == PivT::ProviderValue);

			if constexpr (IsHostObject<MatT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				LA_ASSUME(A.Cols() == A.Rows());
				LA_ASSUME(P.Size() >= A.Rows());
				return host::kernel::plu::Factor(A.Data(), P.Data(), CommonRows(A), CommonLeadingDimension(A));
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::plu::Factor(A, P);
#else
				if constexpr (host::detail::overrideLapack)
				{
	#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
					if (std::min(A.Rows(), A.Cols()) > 64u)
						return host::lapacke::plu::Factor(A, P);
	#endif
					LA_ASSUME(A.Cols() == A.Rows());
					LA_ASSUME(P.Size() >= A.Rows());
					return host::kernel::plu::Factor(A.Data(), P.Data(), CommonRows(A), CommonLeadingDimension(A));
				}
				else
					return host::lapacke::plu::Factor(A, P);
#endif
			}
			else
				return device::lapacke::plu::Factor(A, P);
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, const IsMatrix auto& A, const IsVector auto& P) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			using PivT = std::remove_cvref_t<decltype(P)>;
			static_assert(RhsT::ProviderValue == MatT::ProviderValue);
			static_assert(RhsT::ProviderValue == PivT::ProviderValue);

			if constexpr (IsHostObject<RhsT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				LA_ASSUME(A.Cols() == A.Rows());
				LA_ASSUME(B.Rows() == A.Rows());
				LA_ASSUME(P.Size() >= A.Rows());
				return host::kernel::plu::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), P.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A),
																				 CommonLeadingDimension(B));
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::plu::Solve<OpM>(B, A, P);
#else
				if constexpr (host::detail::overrideLapack)
				{
					LA_ASSUME(A.Cols() == A.Rows());
					LA_ASSUME(B.Rows() == A.Rows());
					LA_ASSUME(P.Size() >= A.Rows());
					return host::kernel::plu::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), P.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A),
																					 CommonLeadingDimension(B));
				}
				else
					return host::lapacke::plu::Solve<OpM>(B, A, P);
#endif
			}
			else
				return device::lapacke::plu::Solve<OpM>(B, A, P);
		}
	}	 // namespace plu

	namespace chol
	{
		[[nodiscard]] inline bool Factor(IsMatrix auto&& A) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;

			if constexpr (IsHostObject<MatT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				LA_ASSUME(A.Cols() == A.Rows());
				return host::kernel::chol::Factor<MatT::Layout>(A.Data(), CommonRows(A), CommonLeadingDimension(A));
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::chol::Factor(A);
#else
				if constexpr (host::detail::overrideLapack)
				{
	#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
					if (A.Rows() > 128u)
						return host::lapacke::chol::Factor(A);
	#endif
					LA_ASSUME(A.Cols() == A.Rows());
					return host::kernel::chol::Factor<MatT::Layout>(A.Data(), CommonRows(A), CommonLeadingDimension(A));
				}
				else
					return host::lapacke::chol::Factor(A);
#endif
			}
			else
				return device::lapacke::chol::Factor(A);
		}

		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, const IsMatrix auto& A) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			static_assert(RhsT::ProviderValue == MatT::ProviderValue);

			if constexpr (IsHostObject<RhsT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				LA_ASSUME(A.Cols() == A.Rows());
				LA_ASSUME(B.Rows() == A.Rows());
				return host::kernel::chol::Solve<MatT::Layout, RhsT::Layout>(B.Data(), A.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A),
																			 CommonLeadingDimension(B));
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::chol::Solve(B, A);
#else
				if constexpr (host::detail::overrideLapack)
				{
					LA_ASSUME(A.Cols() == A.Rows());
					LA_ASSUME(B.Rows() == A.Rows());
					return host::kernel::chol::Solve<MatT::Layout, RhsT::Layout>(B.Data(), A.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A),
																				 CommonLeadingDimension(B));
				}
				else
					return host::lapacke::chol::Solve(B, A);
#endif
			}
			else
				return device::lapacke::chol::Solve(B, A);
		}
	}	 // namespace chol

	namespace qr
	{
		[[nodiscard]] inline bool Factor(IsMatrix auto&& A, IsVector auto&& tau) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			using TauT = std::remove_cvref_t<decltype(tau)>;
			static_assert(MatT::ProviderValue == TauT::ProviderValue);

			if constexpr (IsHostObject<MatT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				LA_ASSUME(A.Cols() == A.Rows());
				LA_ASSUME(tau.Size() >= A.Rows());
				return host::kernel::qr::Factor(A.Data(), tau.Data(), CommonRows(A), CommonLeadingDimension(A));
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::qr::Factor(A, tau);
#else
				if constexpr (host::detail::overrideLapack)
				{
	#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
					if (std::min(A.Rows(), A.Cols()) > 64u)
						return host::lapacke::qr::Factor(A, tau);
	#endif
					LA_ASSUME(A.Cols() == A.Rows());
					LA_ASSUME(tau.Size() >= A.Rows());
					return host::kernel::qr::Factor(A.Data(), tau.Data(), CommonRows(A), CommonLeadingDimension(A));
				}
				else
					return host::lapacke::qr::Factor(A, tau);
#endif
			}
			else
				return device::lapacke::qr::Factor(A, tau);
		}

		[[nodiscard]] inline bool Factor(IsMatrix auto&& A, IsVector auto&& tau, std::uintptr_t& workPtr, std::size_t& workSize) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			using TauT = std::remove_cvref_t<decltype(tau)>;
			static_assert(MatT::ProviderValue == TauT::ProviderValue);

			if constexpr (IsHostObject<MatT>)
				return Factor(A, tau);
			else
				return device::lapacke::qr::Factor(A, tau, workPtr, workSize);
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, const IsMatrix auto& A, const IsVector auto& tau) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			using TauT = std::remove_cvref_t<decltype(tau)>;
			static_assert(RhsT::ProviderValue == MatT::ProviderValue);
			static_assert(RhsT::ProviderValue == TauT::ProviderValue);

			if constexpr (IsHostObject<RhsT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				LA_ASSUME(A.Cols() == A.Rows());
				LA_ASSUME(B.Rows() == A.Rows());
				LA_ASSUME(tau.Size() >= A.Rows());
				return host::kernel::qr::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), tau.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A),
																				CommonLeadingDimension(B));
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::qr::Solve<OpM>(B, A, tau);
#else
				if constexpr (host::detail::overrideLapack)
				{
					LA_ASSUME(A.Cols() == A.Rows());
					LA_ASSUME(B.Rows() == A.Rows());
					LA_ASSUME(tau.Size() >= A.Rows());
					return host::kernel::qr::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), tau.Data(), CommonRows(A), CommonCols(B), CommonLeadingDimension(A),
																					CommonLeadingDimension(B));
				}
				else
					return host::lapacke::qr::Solve<OpM>(B, A, tau);
#endif
			}
			else
				return device::lapacke::qr::Solve<OpM>(B, A, tau);
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, const IsMatrix auto& A, const IsVector auto& tau, const std::uintptr_t workPtr,
										const std::size_t workSize) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			using TauT = std::remove_cvref_t<decltype(tau)>;
			static_assert(RhsT::ProviderValue == MatT::ProviderValue);
			static_assert(RhsT::ProviderValue == TauT::ProviderValue);

			if constexpr (IsHostObject<RhsT>)
				return Solve<OpM>(B, A, tau);
			else
				return device::lapacke::qr::Solve<OpM>(B, A, tau, workPtr, workSize);
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, IsMatrix auto&& A) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			static_assert(RhsT::ProviderValue == MatT::ProviderValue);

			if constexpr (IsHostObject<MatT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				LA_ASSUME(B.Rows() >= std::max(A.Rows(), A.Cols()));
				return host::kernel::qr::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), CommonRows(A), CommonCols(A), CommonCols(B), CommonLeadingDimension(A),
																				CommonLeadingDimension(B));
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::qr::Solve<OpM>(B, A);
#else
				if constexpr (host::detail::overrideLapack)
				{
					LA_ASSUME(B.Rows() >= std::max(A.Rows(), A.Cols()));
					return host::kernel::qr::Solve<MatT::Layout, RhsT::Layout, OpM>(B.Data(), A.Data(), CommonRows(A), CommonCols(A), CommonCols(B), CommonLeadingDimension(A),
																					CommonLeadingDimension(B));
				}
				else
					return host::lapacke::qr::Solve<OpM>(B, A);
#endif
			}
			else
				return device::lapacke::qr::Solve<OpM>(B, A);
		}
	}	 // namespace qr

	namespace svd
	{
		[[nodiscard]] inline bool Factor(IsMatrix auto&& A, IsVector auto&& sigma, IsMatrix auto&& U, IsMatrix auto&& VT) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			using SigmaT = std::remove_cvref_t<decltype(sigma)>;
			using UT = std::remove_cvref_t<decltype(U)>;
			using VTT = std::remove_cvref_t<decltype(VT)>;
			static_assert(MatT::ProviderValue == SigmaT::ProviderValue);
			static_assert(MatT::ProviderValue == UT::ProviderValue);
			static_assert(MatT::ProviderValue == VTT::ProviderValue);

			if constexpr (IsHostObject<MatT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				const auto m = CommonRows(A);
				const auto n = CommonCols(A);
				const auto k = std::min(m, n);
				LA_ASSUME(sigma.Size() == k);
				LA_ASSUME(U.Rows() == m);
				LA_ASSUME(U.Cols() >= k);
				LA_ASSUME(VT.Rows() >= k);
				LA_ASSUME(VT.Cols() == n);
				return host::kernel::svd::Factor<MatT::Layout, UT::Layout, VTT::Layout>(A.Data(), sigma.Data(), U.Data(), VT.Data(), m, n, CommonLeadingDimension(A),
																						CommonLeadingDimension(U), CommonLeadingDimension(VT));
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::svd::Factor(A, sigma, U, VT);
#else
				if constexpr (host::detail::overrideLapack)
				{
	#if defined(LA_USE_MKL) || defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
					if (std::min(A.Rows(), A.Cols()) > 256u)
						return host::lapacke::svd::Factor(A, sigma, U, VT);
	#endif
					const auto m = CommonRows(A);
					const auto n = CommonCols(A);
					const auto k = std::min(m, n);
					LA_ASSUME(sigma.Size() == k);
					LA_ASSUME(U.Rows() == m);
					LA_ASSUME(U.Cols() >= k);
					LA_ASSUME(VT.Rows() >= k);
					LA_ASSUME(VT.Cols() == n);
					return host::kernel::svd::Factor<MatT::Layout, UT::Layout, VTT::Layout>(A.Data(), sigma.Data(), U.Data(), VT.Data(), m, n, CommonLeadingDimension(A),
																							CommonLeadingDimension(U), CommonLeadingDimension(VT));
				}
				else
					return host::lapacke::svd::Factor(A, sigma, U, VT);
#endif
			}
			else
				return device::lapacke::svd::Factor(A, sigma, U, VT);
		}

		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, const IsVector auto& sigma, const IsMatrix auto& U, const IsMatrix auto& VT) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using SigmaT = std::remove_cvref_t<decltype(sigma)>;
			using UT = std::remove_cvref_t<decltype(U)>;
			using VTT = std::remove_cvref_t<decltype(VT)>;
			static_assert(RhsT::ProviderValue == SigmaT::ProviderValue);
			static_assert(RhsT::ProviderValue == UT::ProviderValue);
			static_assert(RhsT::ProviderValue == VTT::ProviderValue);

			if constexpr (IsHostObject<RhsT>)
			{
#if defined(LA_FORCE_KERNEL_SOLVERS)
				const auto m = CommonRows(U);
				const auto n = CommonCols(VT);
				LA_ASSUME(B.Rows() >= std::max(m, n));
				return host::kernel::svd::Solve<RhsT::Layout, UT::Layout, VTT::Layout>(B.Data(), sigma.Data(), U.Data(), VT.Data(), m, n, sigma.Size(), CommonCols(B),
																					   CommonLeadingDimension(B), CommonLeadingDimension(U), CommonLeadingDimension(VT));
#elif defined(LA_FORCE_BACKEND_SOLVERS)
				return host::lapacke::svd::Solve(B, sigma, U, VT);
#else
				if constexpr (host::detail::overrideLapack)
				{
					const auto m = CommonRows(U);
					const auto n = CommonCols(VT);
					LA_ASSUME(B.Rows() >= std::max(m, n));
					return host::kernel::svd::Solve<RhsT::Layout, UT::Layout, VTT::Layout>(B.Data(), sigma.Data(), U.Data(), VT.Data(), m, n, sigma.Size(), CommonCols(B),
																						   CommonLeadingDimension(B), CommonLeadingDimension(U), CommonLeadingDimension(VT));
				}
				else
					return host::lapacke::svd::Solve(B, sigma, U, VT);
#endif
			}
			else
				return device::lapacke::svd::Solve(B, sigma, U, VT);
		}

		[[nodiscard]] inline bool Solve(IsMatrix auto&& B, IsMatrix auto&& A, IsVector auto&& sigma,
										const typename std::remove_cvref_t<decltype(A)>::ScalarType singularValueTolerance = -1) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			using SigmaT = std::remove_cvref_t<decltype(sigma)>;
			static_assert(RhsT::ProviderValue == MatT::ProviderValue);
			static_assert(RhsT::ProviderValue == SigmaT::ProviderValue);

			if constexpr (IsHostObject<MatT>)
				return host::lapacke::svd::Solve(B, A, sigma, singularValueTolerance);
			else
				return device::lapacke::svd::Solve(B, A, sigma, singularValueTolerance);
		}
	}	 // namespace svd
}	 // namespace la
