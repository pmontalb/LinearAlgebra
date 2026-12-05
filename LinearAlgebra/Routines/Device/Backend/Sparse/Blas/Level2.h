#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool SparseDot(RealT* const __restrict y, const std::size_t sizeY, const std::uintptr_t csrHandle, const RealT* const __restrict values,
								 const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRows, const std::size_t nCols,
								 const std::size_t nnz, const RealT* const __restrict x, const std::size_t sizeX, std::uintptr_t& workPtr, std::size_t& workSize,
								 const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept;
	template<typename RealT>
	[[nodiscard]] bool BatchedSparseDot(RealT* const __restrict y, const std::size_t ldY, const std::size_t nRowsY, const RealT* const __restrict values,
										const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRowsA, const std::size_t nColsA,
										const std::size_t nnzPerCube, const std::size_t nCubes, const RealT* const __restrict x, const std::size_t ldX, const std::size_t nRowsX,
										const std::size_t strideRowsA, const std::size_t strideValuesA, const std::size_t strideX, const MatrixOperation opA, const RealT alpha,
										const RealT beta) noexcept;

	extern template bool SparseDot(float* const __restrict, const std::size_t, const std::uintptr_t, const float* const __restrict, const int* const __restrict,
								   const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float* const __restrict, const std::size_t,
								   std::uintptr_t&, std::size_t&, const MatrixOperation, const float, const float) noexcept;
	extern template bool SparseDot(double* const __restrict, const std::size_t, const std::uintptr_t, const double* const __restrict, const int* const __restrict,
								   const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double* const __restrict, const std::size_t,
								   std::uintptr_t&, std::size_t&, const MatrixOperation, const double, const double) noexcept;

	extern template bool BatchedSparseDot(float* const __restrict, const std::size_t, const std::size_t, const float* const __restrict, const int* const __restrict,
										  const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										  const float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										  const MatrixOperation, const float, const float) noexcept;
	extern template bool BatchedSparseDot(double* const __restrict, const std::size_t, const std::size_t, const double* const __restrict, const int* const __restrict,
										  const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										  const double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
										  const MatrixOperation, const double, const double) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool SparseDot(RealT* const __restrict, const std::size_t, const std::uintptr_t, const RealT* const __restrict, const int* const __restrict,
										const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const RealT* const __restrict, const std::size_t,
										std::uintptr_t&, std::size_t&, const MatrixOperation, const RealT, const RealT) noexcept
	{
		LA_FAIL();
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool BatchedSparseDot(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict, const int* const __restrict,
											   const int* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
											   const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::size_t,
											   const MatrixOperation, const RealT, const RealT) noexcept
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
	LA_ALWAYS_INLINE void CsrSpMv(IsVector auto&& y, const SparseMatrixExpression auto& A, const IsVector auto& x,
								  const typename std::remove_cvref_t<decltype(y)>::ScalarType alpha = 1,
								  const typename std::remove_cvref_t<decltype(y)>::ScalarType beta = 0) noexcept
	{
		using YType = std::remove_cvref_t<decltype(y)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using XType = std::remove_cvref_t<decltype(x)>;
		using RealT = typename YType::ScalarType;
		static_assert(YType::ProviderValue == AType::ProviderValue);
		static_assert(YType::ProviderValue == XType::ProviderValue);
		static_assert(!IsHostObject<YType> && !IsHostObject<AType> && !IsHostObject<XType>);
		LA_ASSUME(y.IsContiguous());
		LA_ASSUME(x.IsContiguous());
		if constexpr (YType::ProviderValue == Provider::cuBlas)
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
			if (!la::routines::cuda::SparseDot(y.Data(), y.Size(), handle, A.Values().Data(), A.InnerIndices().Data(), A.OuterPointers().Data(), A.Rows(), A.Cols(), A.NonZeroes(),
											   x.Data(), x.Size(), workPtr, workSize, OpA, alpha, beta))
				std::abort();	 // LCOV_EXCL_LINE
			if (workPtr != 0x0)
			{
				// NOLINTNEXTLINE
				auto* ptr = reinterpret_cast<RealT*>(workPtr);
				la::routines::device::Free<YType::ProviderValue>(ptr);
			}
			if (tempHandle)
			{
				if (!la::routines::cuda::FreeCsrHandle<RealT>(handle))
					std::abort();	 // LCOV_EXCL_LINE
			}
		}
		else
			StaticAssertFail<YType::ProviderValue>();
	}
}	 // namespace la::device::cblas

#endif
