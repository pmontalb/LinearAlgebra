#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Device/Backend/Dense/Lapack/Lapack.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

namespace la::routines::device
{
	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool LuFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, int* const __restrict pivot) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(pivot != nullptr);
		LA_ASSUME(nRows > 0);
		if constexpr (DomainT == MemoryDomain::Device)
			return la::routines::cuda::LuFactorization(A, nRows, ldA, pivot);
		else
			StaticAssertFail<DomainT>();
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool LuSolve(const RealT* const __restrict luFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
												const std::size_t nColsRhs, const std::size_t ldRhs, const int* const __restrict pivot, const MatrixOperation opA) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(luFactorization != nullptr);
		LA_ASSUME(rhs != nullptr);
		LA_ASSUME(pivot != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nColsRhs > 0);
		if constexpr (DomainT == MemoryDomain::Device)
			return la::routines::cuda::LuSolve(luFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, pivot, opA);
		else
			StaticAssertFail<DomainT>();
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool CholeskyFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(nRows > 0);
		if constexpr (DomainT == MemoryDomain::Device)
			return la::routines::cuda::CholeskyFactorization(A, nRows, ldA);
		else
			StaticAssertFail<DomainT>();
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool CholeskySolve(const RealT* const __restrict cholFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
													  const std::size_t nColsRhs, const std::size_t ldRhs) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(cholFactorization != nullptr);
		LA_ASSUME(rhs != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nColsRhs > 0);
		if constexpr (DomainT == MemoryDomain::Device)
			return la::routines::cuda::CholeskySolve(cholFactorization, nRows, ldA, rhs, nColsRhs, ldRhs);
		else
			StaticAssertFail<DomainT>();
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool QrFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict tau,
														std::uintptr_t& workPtr, std::size_t& workSize) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(A != nullptr);
		LA_ASSUME(tau != nullptr);
		LA_ASSUME(nRows > 0);
		if constexpr (DomainT == MemoryDomain::Device)
			return la::routines::cuda::QrFactorization(A, nRows, ldA, tau, workPtr, workSize);
		else
			StaticAssertFail<DomainT>();
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool QrSolve(const RealT* const __restrict qrFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
												const std::size_t nColsRhs, const std::size_t ldRhs, const RealT* const __restrict tau, const std::uintptr_t workPtr,
												const std::size_t workSize, const MatrixOperation opA) noexcept
	{
		static_assert(OnDevice<DomainT>());
		LA_ASSUME(qrFactorization != nullptr);
		LA_ASSUME(rhs != nullptr);
		LA_ASSUME(tau != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nColsRhs > 0);
		if constexpr (DomainT == MemoryDomain::Device)
			return la::routines::cuda::QrSolve(qrFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, tau, workPtr, workSize, opA);
		else
			StaticAssertFail<DomainT>();
	}
}	 // namespace la::routines::device
