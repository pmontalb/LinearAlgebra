#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::uintptr_t csrHandle,
									  const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC, const std::size_t ldC, std::uintptr_t& workPtr,
									  std::size_t& workSize, const bool preprocess, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept;
	template<typename RealT>
	[[nodiscard]] bool BatchedSparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::size_t nCubes,
											 const std::uintptr_t csrHandle, const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC,
											 const std::size_t ldC, const std::size_t nCubesC, std::uintptr_t& workPtr, std::size_t& workSize, const bool preprocess,
											 const std::size_t strideRowsB, const std::size_t strideValuesB, const std::size_t strideC, const MatrixOperation opB,
											 const RealT alpha, const RealT beta) noexcept;

	extern template bool SparseMultiply(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t, const float* const __restrict,
										const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&, std::size_t&, const bool, const MatrixOperation, const float,
										const float) noexcept;
	extern template bool SparseMultiply(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t, const double* const __restrict,
										const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&, std::size_t&, const bool, const MatrixOperation, const double,
										const double) noexcept;

	extern template bool BatchedSparseMultiply(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t,
											   const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&,
											   std::size_t&, const bool, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const float,
											   const float) noexcept;
	extern template bool BatchedSparseMultiply(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t,
											   const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&,
											   std::size_t&, const bool, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const double,
											   const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool SparseMultiply(RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t,
											 const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&, std::size_t&, const bool,
											 const MatrixOperation, const RealT, const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool BatchedSparseMultiply(RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::uintptr_t,
													const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, std::uintptr_t&,
													std::size_t&, const bool, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const RealT,
													const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
}	 // namespace la::routines::cuda

#endif

#ifndef __CUDACC__

#include "Enums/Provider.h"
#include "Routines/Device/Backend/Sparse/CuSparseCsrHandle.h"
#include "Routines/Device/MemoryManager.h"
#include "Utilities/Concepts.h"

#include <cstdlib>
#include <type_traits>

namespace la::device::cblas
{
	template<MatrixOperation OpA = MatrixOperation::NoOp>
	LA_ALWAYS_INLINE void CsrSpMm(IsMatrix auto&& C, const SparseMatrixExpression auto& A, const IsMatrix auto& B,
								  const typename std::remove_cvref_t<decltype(C)>::ScalarType alpha = 1,
								  const typename std::remove_cvref_t<decltype(C)>::ScalarType beta = 0) noexcept
	{
		using CType = std::remove_cvref_t<decltype(C)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(B)>;
		using RealT = typename CType::ScalarType;
		static_assert(CType::ProviderValue == AType::ProviderValue);
		static_assert(CType::ProviderValue == BType::ProviderValue);
		static_assert(!IsHostObject<CType> && !IsHostObject<AType> && !IsHostObject<BType>);
		LA_ASSUME(C.IsInnerContiguous());
		LA_ASSUME(B.IsInnerContiguous());
		if constexpr (CType::ProviderValue == Provider::cuBlas)
		{
			auto handle = A.ThirdPartyHandle();
			const auto tempHandle = (handle == 0x0);
			if (tempHandle)
			{
				if (!la::routines::cuda::AllocateCsrHandle(handle, const_cast<RealT*>(A.Values().Data()), const_cast<int*>(A.InnerIndices().Data()),
														   const_cast<int*>(A.OuterPointers().Data()), A.Rows(), A.Cols(), A.NonZeroes()))
					std::abort();	 // LCOV_EXCL_LINE
			}
			auto workPtr = std::uintptr_t { 0x0 };
			auto workSize = std::size_t { 0 };
			if (!la::routines::cuda::SparseMultiply(C.Data(), C.Rows(), C.Cols(), C.LeadingDimension(), handle, B.Data(), B.Rows(), B.Cols(), B.LeadingDimension(), workPtr,
													workSize, false, OpA, alpha, beta))
				std::abort();	 // LCOV_EXCL_LINE
			if (workPtr != 0x0)
			{
				// NOLINTNEXTLINE
				auto* ptr = reinterpret_cast<RealT*>(workPtr);
				la::routines::device::Free<CType::ProviderValue>(ptr);
			}
			if (tempHandle)
			{
				if (!la::routines::cuda::FreeCsrHandle<RealT>(handle))
					std::abort();	 // LCOV_EXCL_LINE
			}
		}
		else
			StaticAssertFail<CType::ProviderValue>();
	}
}	 // namespace la::device::cblas

#endif
