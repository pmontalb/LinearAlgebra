#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	namespace plu
	{
		template<typename RealT>
		[[nodiscard]] bool Factor(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, int* const __restrict pivot) noexcept;
		template<typename RealT>
		[[nodiscard]] bool Solve(const RealT* const __restrict luFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
								 const std::size_t nColsRhs, const std::size_t ldRhs, const int* const __restrict pivot, const MatrixOperation opA) noexcept;
	}	 // namespace plu

	namespace chol
	{
		template<typename RealT>
		[[nodiscard]] bool Factor(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA) noexcept;
		template<typename RealT>
		[[nodiscard]] bool Solve(const RealT* const __restrict cholFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
								 const std::size_t nColsRhs, const std::size_t ldRhs) noexcept;
	}	 // namespace chol

	namespace qr
	{
		template<typename RealT>
		[[nodiscard]] bool Factor(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict tau, std::uintptr_t& workPtr,
								  std::size_t& workSize) noexcept;
		template<typename RealT>
		[[nodiscard]] bool Solve(const RealT* const __restrict qrFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
								 const std::size_t nColsRhs, const std::size_t ldRhs, const RealT* const __restrict tau, const std::uintptr_t workPtr,
								 const std::size_t workSize, const MatrixOperation opA) noexcept;
		template<typename RealT>
		[[nodiscard]] bool Solve(RealT* const __restrict B, const std::size_t nrhs, const std::size_t ldB, RealT* const __restrict A, const std::size_t m, const std::size_t n,
								 const std::size_t ldA, const MatrixOperation opA) noexcept;
	}	 // namespace qr

	namespace svd
	{
		template<typename RealT>
		[[nodiscard]] bool Factor(RealT* const __restrict A, const std::size_t m, const std::size_t n, const std::size_t ldA, RealT* const __restrict sigma,
								  RealT* const __restrict U, const std::size_t ldU, RealT* const __restrict VT, const std::size_t ldVT) noexcept;
		template<typename RealT>
		[[nodiscard]] bool Solve(RealT* const __restrict B, const std::size_t nrhs, const std::size_t ldB, const RealT* const __restrict sigma,
								 const RealT* const __restrict U, const std::size_t m, const std::size_t ldU, const RealT* const __restrict VT, const std::size_t n,
								 const std::size_t ldVT, const std::size_t k, const RealT singularValueTolerance = RealT { -1 }) noexcept;
		template<typename RealT>
		[[nodiscard]] bool Solve(RealT* const __restrict B, const std::size_t nrhs, const std::size_t ldB, RealT* const __restrict A, const std::size_t m, const std::size_t n,
								 const std::size_t ldA, RealT* const __restrict sigma, const RealT singularValueTolerance = RealT { -1 }) noexcept;
	}	 // namespace svd

	extern template bool plu::Factor(float* const __restrict, const std::size_t, const std::size_t, int* const __restrict) noexcept;
	extern template bool plu::Factor(double* const __restrict, const std::size_t, const std::size_t, int* const __restrict) noexcept;

	extern template bool plu::Solve(const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
									const int* const __restrict, const MatrixOperation) noexcept;
	extern template bool plu::Solve(const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
									const int* const __restrict, const MatrixOperation) noexcept;

	extern template bool chol::Factor(float* const __restrict, const std::size_t, const std::size_t) noexcept;
	extern template bool chol::Factor(double* const __restrict, const std::size_t, const std::size_t) noexcept;

	extern template bool chol::Solve(const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t) noexcept;
	extern template bool chol::Solve(const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t,
									 const std::size_t) noexcept;

	extern template bool qr::Factor(float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, std::uintptr_t&, std::size_t&) noexcept;
	extern template bool qr::Factor(double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, std::uintptr_t&, std::size_t&) noexcept;

	extern template bool qr::Solve(const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
								   const float* const __restrict, const std::uintptr_t, const std::size_t, const MatrixOperation) noexcept;
	extern template bool qr::Solve(const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
								   const double* const __restrict, const std::uintptr_t, const std::size_t, const MatrixOperation) noexcept;

	extern template bool qr::Solve(float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
								   const std::size_t, const MatrixOperation) noexcept;
	extern template bool qr::Solve(double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
								   const std::size_t, const MatrixOperation) noexcept;

	extern template bool svd::Factor(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, float* const __restrict, float* const __restrict,
									 const std::size_t, float* const __restrict, const std::size_t) noexcept;
	extern template bool svd::Factor(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, double* const __restrict, double* const __restrict,
									 const std::size_t, double* const __restrict, const std::size_t) noexcept;

	extern template bool svd::Solve(float* const __restrict, const std::size_t, const std::size_t, const float* const __restrict, const float* const __restrict,
									const std::size_t, const std::size_t, const float* const __restrict, const std::size_t, const std::size_t, const std::size_t,
									const float) noexcept;
	extern template bool svd::Solve(double* const __restrict, const std::size_t, const std::size_t, const double* const __restrict, const double* const __restrict,
									const std::size_t, const std::size_t, const double* const __restrict, const std::size_t, const std::size_t, const std::size_t,
									const double) noexcept;

	extern template bool svd::Solve(float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
									const std::size_t, float* const __restrict, const float) noexcept;
	extern template bool svd::Solve(double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
									const std::size_t, double* const __restrict, const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	namespace plu
	{
		template<typename RealT>
		[[nodiscard]] inline bool Factor(RealT* const __restrict, const std::size_t, const std::size_t, int* const __restrict) noexcept
		{
			LA_FAIL();
			return false;
		}
		template<typename RealT>
		[[nodiscard]] inline bool Solve(const RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,
										const int* const __restrict, const MatrixOperation) noexcept
		{
			LA_FAIL();
			return false;
		}
	}	 // namespace plu

	namespace chol
	{
		template<typename RealT>
		[[nodiscard]] inline bool Factor(RealT* const __restrict, const std::size_t, const std::size_t) noexcept
		{
			LA_FAIL();
			return false;
		}
		template<typename RealT>
		[[nodiscard]] inline bool Solve(const RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict, const std::size_t,
										const std::size_t) noexcept
		{
			LA_FAIL();
			return false;
		}
	}	 // namespace chol

	namespace qr
	{
		template<typename RealT>
		[[nodiscard]] inline bool Factor(RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict, std::uintptr_t&, std::size_t&) noexcept
		{
			LA_FAIL();
			return false;
		}
		template<typename RealT>
		[[nodiscard]] inline bool Solve(const RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,
										const RealT* const __restrict, const std::uintptr_t, const std::size_t, const MatrixOperation) noexcept
		{
			LA_FAIL();
			return false;
		}
		template<typename RealT>
		[[nodiscard]] inline bool Solve(RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,
										const std::size_t, const MatrixOperation) noexcept
		{
			LA_FAIL();
			return false;
		}
	}	 // namespace qr

	namespace svd
	{
		template<typename RealT>
		[[nodiscard]] inline bool Factor(RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, RealT* const __restrict, RealT* const __restrict,
										 const std::size_t, RealT* const __restrict, const std::size_t) noexcept
		{
			LA_FAIL();
			return false;
		}
		template<typename RealT>
		[[nodiscard]] inline bool Solve(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict, const RealT* const __restrict,
										const std::size_t, const std::size_t, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t,
										const RealT = RealT { -1 }) noexcept
		{
			LA_FAIL();
			return false;
		}
		template<typename RealT>
		[[nodiscard]] inline bool Solve(RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,
										const std::size_t, RealT* const __restrict, const RealT = RealT { -1 }) noexcept
		{
			LA_FAIL();
			return false;
		}
	}	 // namespace svd
}	 // namespace la::routines::cuda

#endif

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool LuFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, int* const __restrict pivot) noexcept
	{
		return plu::Factor(A, nRows, ldA, pivot);
	}
	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool LuSolve(const RealT* const __restrict luFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
												const std::size_t nColsRhs, const std::size_t ldRhs, const int* const __restrict pivot, const MatrixOperation opA) noexcept
	{
		return plu::Solve(luFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, pivot, opA);
	}
	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool CholeskyFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA) noexcept
	{
		return chol::Factor(A, nRows, ldA);
	}
	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool CholeskySolve(const RealT* const __restrict cholFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
													  const std::size_t nColsRhs, const std::size_t ldRhs) noexcept
	{
		return chol::Solve(cholFactorization, nRows, ldA, rhs, nColsRhs, ldRhs);
	}
	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool QrFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict tau,
														std::uintptr_t& workPtr, std::size_t& workSize) noexcept
	{
		return qr::Factor(A, nRows, ldA, tau, workPtr, workSize);
	}
	template<typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool QrSolve(const RealT* const __restrict qrFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
												const std::size_t nColsRhs, const std::size_t ldRhs, const RealT* const __restrict tau, const std::uintptr_t workPtr,
												const std::size_t workSize, const MatrixOperation opA) noexcept
	{
		return qr::Solve(qrFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, tau, workPtr, workSize, opA);
	}
}	 // namespace la::routines::cuda

#ifndef __CUDACC__

#include "Enums/Provider.h"
#include "Routines/Device/Extensions.h"
#include "Routines/Device/MemoryManager.h"
#include "Utilities/Concepts.h"

#include <type_traits>

namespace la::device::lapacke
{
	[[nodiscard]] LA_ALWAYS_INLINE auto InfinityNorm(const IsVector auto& x) noexcept
	{
		using XType = std::remove_cvref_t<decltype(x)>;
		static_assert(!IsHostObject<XType>);
		LA_ASSUME(x.IsContiguous());
		return la::routines::device::AbsMax<XType::ProviderValue>(x.Data(), x.Size());
	}

	namespace plu
	{
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(IsMatrix auto&& A, IsVector auto&& P) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			using PivT = std::remove_cvref_t<decltype(P)>;
			static_assert(MatT::ProviderValue == PivT::ProviderValue);
			static_assert(!IsHostObject<MatT> && !IsHostObject<PivT>);
			LA_ASSUME(A.IsInnerContiguous());
			LA_ASSUME(P.IsContiguous());
			if constexpr (MatT::ProviderValue == Provider::cuBlas)
				return la::routines::cuda::plu::Factor(A.Data(), A.Rows(), A.LeadingDimension(), P.Data());
			else
				StaticAssertFail<MatT::ProviderValue>();
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, const IsMatrix auto& A, const IsVector auto& P) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			using PivT = std::remove_cvref_t<decltype(P)>;
			static_assert(RhsT::ProviderValue == MatT::ProviderValue);
			static_assert(RhsT::ProviderValue == PivT::ProviderValue);
			static_assert(!IsHostObject<RhsT> && !IsHostObject<MatT> && !IsHostObject<PivT>);
			LA_ASSUME(A.IsInnerContiguous());
			LA_ASSUME(B.IsInnerContiguous());
			LA_ASSUME(P.IsContiguous());
			if constexpr (RhsT::ProviderValue == Provider::cuBlas)
				return la::routines::cuda::plu::Solve(A.Data(), A.Rows(), A.LeadingDimension(), B.Data(), B.Cols(), B.LeadingDimension(), P.Data(), OpM);
			else
				StaticAssertFail<RhsT::ProviderValue>();
		}
	}	 // namespace plu

	namespace chol
	{
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(IsMatrix auto&& A) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			static_assert(!IsHostObject<MatT>);
			LA_ASSUME(A.IsInnerContiguous());
			if constexpr (MatT::ProviderValue == Provider::cuBlas)
				return la::routines::cuda::chol::Factor(A.Data(), A.Rows(), A.LeadingDimension());
			else
				StaticAssertFail<MatT::ProviderValue>();
		}

		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, const IsMatrix auto& A) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			static_assert(RhsT::ProviderValue == MatT::ProviderValue);
			static_assert(!IsHostObject<RhsT> && !IsHostObject<MatT>);
			LA_ASSUME(A.IsInnerContiguous());
			LA_ASSUME(B.IsInnerContiguous());
			if constexpr (RhsT::ProviderValue == Provider::cuBlas)
				return la::routines::cuda::chol::Solve(A.Data(), A.Rows(), A.LeadingDimension(), B.Data(), B.Cols(), B.LeadingDimension());
			else
				StaticAssertFail<RhsT::ProviderValue>();
		}
	}	 // namespace chol

	namespace qr
	{
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(IsMatrix auto&& A, IsVector auto&& tau, std::uintptr_t& workPtr, std::size_t& workSize) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			using TauT = std::remove_cvref_t<decltype(tau)>;
			static_assert(MatT::ProviderValue == TauT::ProviderValue);
			static_assert(!IsHostObject<MatT> && !IsHostObject<TauT>);
			LA_ASSUME(A.IsInnerContiguous());
			LA_ASSUME(tau.IsContiguous());
			if constexpr (MatT::ProviderValue == Provider::cuBlas)
				return la::routines::cuda::qr::Factor(A.Data(), A.Rows(), A.LeadingDimension(), tau.Data(), workPtr, workSize);
			else
				StaticAssertFail<MatT::ProviderValue>();
		}

		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(IsMatrix auto&& A, IsVector auto&& tau) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			auto workPtr = std::uintptr_t { 0x0 };
			auto workSize = std::size_t { 0 };
			const auto ok = Factor(A, tau, workPtr, workSize);
			if (workPtr != 0x0)
			{
				// NOLINTNEXTLINE
				auto* ptr = reinterpret_cast<typename MatT::ScalarType*>(workPtr);
				la::routines::device::Free<MatT::ProviderValue>(ptr);
			}
			return ok;
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, const IsMatrix auto& A, const IsVector auto& tau, const std::uintptr_t workPtr,
												  const std::size_t workSize) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			using TauT = std::remove_cvref_t<decltype(tau)>;
			static_assert(RhsT::ProviderValue == MatT::ProviderValue);
			static_assert(RhsT::ProviderValue == TauT::ProviderValue);
			static_assert(!IsHostObject<RhsT> && !IsHostObject<MatT> && !IsHostObject<TauT>);
			LA_ASSUME(A.IsInnerContiguous());
			LA_ASSUME(B.IsInnerContiguous());
			LA_ASSUME(tau.IsContiguous());
			if constexpr (RhsT::ProviderValue == Provider::cuBlas)
				return la::routines::cuda::qr::Solve(A.Data(), A.Rows(), A.LeadingDimension(), B.Data(), B.Cols(), B.LeadingDimension(), tau.Data(), workPtr, workSize, OpM);
			else
				StaticAssertFail<RhsT::ProviderValue>();
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, const IsMatrix auto& A, const IsVector auto& tau) noexcept
		{
			return Solve<OpM>(B, A, tau, 0x0, 0);
		}

		template<MatrixOperation OpM = MatrixOperation::NoOp>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, IsMatrix auto&& A) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			static_assert(RhsT::ProviderValue == MatT::ProviderValue);
			static_assert(!IsHostObject<RhsT> && !IsHostObject<MatT>);
			LA_ASSUME(A.IsInnerContiguous());
			LA_ASSUME(B.IsInnerContiguous());
			if constexpr (MatT::ProviderValue == Provider::cuBlas)
				return la::routines::cuda::qr::Solve(B.Data(), B.Cols(), B.LeadingDimension(), A.Data(), A.Rows(), A.Cols(), A.LeadingDimension(), OpM);
			else
				StaticAssertFail<MatT::ProviderValue>();
		}
	}	 // namespace qr

	namespace svd
	{
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(IsMatrix auto&& A, IsVector auto&& sigma, IsMatrix auto&& U, IsMatrix auto&& VT) noexcept
		{
			using MatT = std::remove_cvref_t<decltype(A)>;
			using SigmaT = std::remove_cvref_t<decltype(sigma)>;
			using UT = std::remove_cvref_t<decltype(U)>;
			using VTT = std::remove_cvref_t<decltype(VT)>;
			static_assert(MatT::ProviderValue == SigmaT::ProviderValue);
			static_assert(MatT::ProviderValue == UT::ProviderValue);
			static_assert(MatT::ProviderValue == VTT::ProviderValue);
			static_assert(!IsHostObject<MatT> && !IsHostObject<SigmaT> && !IsHostObject<UT> && !IsHostObject<VTT>);
			LA_ASSUME(A.IsInnerContiguous());
			LA_ASSUME(sigma.IsContiguous());
			LA_ASSUME(U.IsInnerContiguous());
			LA_ASSUME(VT.IsInnerContiguous());
			if constexpr (MatT::ProviderValue == Provider::cuBlas)
				return la::routines::cuda::svd::Factor(A.Data(), A.Rows(), A.Cols(), A.LeadingDimension(), sigma.Data(), U.Data(), U.LeadingDimension(), VT.Data(),
													   VT.LeadingDimension());
			else
				StaticAssertFail<MatT::ProviderValue>();
		}

		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, const IsVector auto& sigma, const IsMatrix auto& U, const IsMatrix auto& VT) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using SigmaT = std::remove_cvref_t<decltype(sigma)>;
			using UT = std::remove_cvref_t<decltype(U)>;
			using VTT = std::remove_cvref_t<decltype(VT)>;
			static_assert(RhsT::ProviderValue == SigmaT::ProviderValue);
			static_assert(RhsT::ProviderValue == UT::ProviderValue);
			static_assert(RhsT::ProviderValue == VTT::ProviderValue);
			static_assert(!IsHostObject<RhsT> && !IsHostObject<SigmaT> && !IsHostObject<UT> && !IsHostObject<VTT>);
			LA_ASSUME(B.IsInnerContiguous());
			LA_ASSUME(sigma.IsContiguous());
			LA_ASSUME(U.IsInnerContiguous());
			LA_ASSUME(VT.IsInnerContiguous());
			if constexpr (RhsT::ProviderValue == Provider::cuBlas)
				return la::routines::cuda::svd::Solve(B.Data(), B.Cols(), B.LeadingDimension(), sigma.Data(), U.Data(), U.Rows(), U.LeadingDimension(), VT.Data(), VT.Cols(),
													  VT.LeadingDimension(), sigma.Size());
			else
				StaticAssertFail<RhsT::ProviderValue>();
		}

		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(IsMatrix auto&& B, IsMatrix auto&& A, IsVector auto&& sigma,
												  const typename std::remove_cvref_t<decltype(A)>::ScalarType singularValueTolerance = -1) noexcept
		{
			using RhsT = std::remove_cvref_t<decltype(B)>;
			using MatT = std::remove_cvref_t<decltype(A)>;
			using SigmaT = std::remove_cvref_t<decltype(sigma)>;
			static_assert(RhsT::ProviderValue == MatT::ProviderValue);
			static_assert(RhsT::ProviderValue == SigmaT::ProviderValue);
			static_assert(!IsHostObject<RhsT> && !IsHostObject<MatT> && !IsHostObject<SigmaT>);
			LA_ASSUME(A.IsInnerContiguous());
			LA_ASSUME(B.IsInnerContiguous());
			LA_ASSUME(sigma.IsContiguous());
			if constexpr (MatT::ProviderValue == Provider::cuBlas)
				return la::routines::cuda::svd::Solve(B.Data(), B.Cols(), B.LeadingDimension(), A.Data(), A.Rows(), A.Cols(), A.LeadingDimension(), sigma.Data(),
													  singularValueTolerance);
			else
				StaticAssertFail<MatT::ProviderValue>();
		}
	}	 // namespace svd
}	 // namespace la::device::lapacke

#endif
