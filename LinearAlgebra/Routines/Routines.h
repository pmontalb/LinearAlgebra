#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/Provider.h"
#include "Routines/Device/Dense/Blas/BlasExtensions.h"
#include "Routines/Device/Dense/Blas/Level1.h"
#include "Routines/Device/Dense/Blas/Level2.h"
#include "Routines/Device/Dense/Blas/Level3.h"
#include "Routines/Device/Dense/Lapack/Lapack.h"
#include "Routines/Device/Extensions.h"
#include "Routines/Device/Initializers.h"
#include "Routines/Device/MemoryManager.h"
#include "Routines/Device/Random.h"
#include "Routines/Device/Sparse/Blas/Level1.h"
#include "Routines/Device/Sparse/Blas/Level2.h"
#include "Routines/Device/Sparse/Blas/Level3.h"
#include "Routines/Device/Sparse/Lapack/Lapack.h"
#include "Routines/Host/Dense/Blas/BlasExtensions.h"
#include "Routines/Host/Dense/Blas/Level1.h"
#include "Routines/Host/Dense/Blas/Level2.h"
#include "Routines/Host/Dense/Blas/Level3.h"
#include "Routines/Host/Dense/Lapack/Lapack.h"
#include "Routines/Host/Sparse/Blas/Level1.h"
#include "Routines/Host/Sparse/Blas/Level2.h"
#include "Routines/Host/Sparse/Blas/Level3.h"
#include "Routines/Host/Sparse/Lapack/Lapack.h"
#include "Host/Extensions.h"
#include "Host/Initializers.h"
#include "Host/MemoryManager.h"
#include "Host/Random.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

namespace la::routines
{
	// ------------------------------------------------------------------------
	// Memory Management
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename T>
	LA_ALWAYS_INLINE void Alloc(T*& ptr, const std::size_t count) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::Alloc<ProviderT>(ptr, count);
		else
			device::Alloc<ProviderT>(ptr, count);
	}

	template<Provider ProviderT, typename T>
	LA_ALWAYS_INLINE void Free(T*& ptr) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::Free<ProviderT>(ptr);
		else
			device::Free<ProviderT>(ptr);
	}

	// ------------------------------------------------------------------------
	// Initializers
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void Copy(RealT* const __restrict dest, const RealT* const __restrict source, const std::size_t count) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::Copy<ProviderT>(dest, source, count);
		else
			device::Copy<ProviderT>(dest, source, count);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void Zero(RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::Zero<ProviderT>(data, count);
		else
			device::Fill<ProviderT>(data, RealT(0), count);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void Fill(RealT* const __restrict data, const RealT value, const std::size_t count) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::Fill<ProviderT>(data, value, count);
		else
			device::Fill<ProviderT>(data, value, count);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void Reciprocal(RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::Reciprocal<ProviderT>(data, count);
		else
			device::Reciprocal<ProviderT>(data, count);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void LinSpace(RealT* const __restrict data, const RealT x0, const RealT x1, const std::size_t count) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::LinSpace<ProviderT>(data, x0, x1, count);
		else
			device::LinSpace<ProviderT>(data, x0, x1, count);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void Eye(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::Eye<ProviderT>(data, nRows, nCols, ld);
		else
			device::Eye<ProviderT>(data, nRows, nCols, ld);
	}

	// ------------------------------------------------------------------------
	// Random
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandUniform(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::RandUniform<ProviderT>(data, count, seed);
		else
			device::RandUniform<ProviderT>(data, count, seed);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandNormal(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::RandNormal<ProviderT>(data, count, seed);
		else
			device::RandNormal<ProviderT>(data, count, seed);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffle(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::RandShuffle<ProviderT>(data, count, seed);
		else
			device::RandShuffle<ProviderT>(data, count, seed);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandShufflePair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t count, const unsigned seed) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::RandShufflePair<ProviderT>(data1, data2, count, seed);
		else
			device::RandShufflePair<ProviderT>(data1, data2, count, seed);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffleColumns(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld, const unsigned seed) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::RandShuffleColumns<ProviderT>(data, nRows, nCols, ld, seed);
		else
			device::RandShuffleColumns<ProviderT>(data, nRows, nCols, ld, seed);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffleColumnsPair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t nRows1, const std::size_t nRows2,
												 const std::size_t nCols, const std::size_t ld1, const std::size_t ld2, const unsigned seed) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::RandShuffleColumnsPair<ProviderT>(data1, data2, nRows1, nRows2, nCols, ld1, ld2, seed);
		else
			device::RandShuffleColumnsPair<ProviderT>(data1, data2, nRows1, nRows2, nCols, ld1, ld2, seed);
	}

	// ------------------------------------------------------------------------
	// Reductions & Extensions
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Sum(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::Sum<ProviderT>(data, count);
		else
			return device::Sum<ProviderT>(data, count);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Min(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::Min<ProviderT>(data, count);
		else
			return device::Min<ProviderT>(data, count);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Max(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::Max<ProviderT>(data, count);
		else
			return device::Max<ProviderT>(data, count);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsMin(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::AbsMin<ProviderT>(data, count);
		else
			return device::AbsMin<ProviderT>(data, count);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsMax(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::AbsMax<ProviderT>(data, count);
		else
			return device::AbsMax<ProviderT>(data, count);
	}

	// ------------------------------------------------------------------------
	// Dense BLAS Level 1
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void AddEqual(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const std::size_t strideZ, const std::size_t strideX,
								   const RealT alpha) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::AddEqual<ProviderT>(z, x, count, strideZ, strideX, alpha);
		else
			device::AddEqual<ProviderT>(z, x, count, strideZ, strideX, alpha);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void Scale(RealT* const __restrict z, const std::size_t count, const std::size_t strideZ, const RealT alpha) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::Scale<ProviderT>(z, count, strideZ, alpha);
		else
			device::Scale<ProviderT>(z, count, strideZ, alpha);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE int ArgAbsMin(const RealT* const __restrict data, const std::size_t count, const std::size_t stride = 1) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::ArgAbsMin<ProviderT>(data, count, stride);
		else
			return device::ArgAbsMin<ProviderT>(data, count, stride);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE int ArgAbsMax(const RealT* const __restrict data, const std::size_t count, const std::size_t stride = 1) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::ArgAbsMax<ProviderT>(data, count, stride);
		else
			return device::ArgAbsMax<ProviderT>(data, count, stride);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Dot(const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count, const std::size_t strideX = 1,
											 const std::size_t strideY = 1) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::Dot<ProviderT>(x, y, count, strideX, strideY);
		else
			return device::Dot<ProviderT>(x, y, count, strideX, strideY);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsoluteSum(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::AbsoluteSum<ProviderT>(x, count, strideX);
		else
			return device::AbsoluteSum<ProviderT>(x, count, strideX);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT EuclideanNorm(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::EuclideanNorm<ProviderT>(x, count, strideX);
		else
			return device::EuclideanNorm<ProviderT>(x, count, strideX);
	}

	// ------------------------------------------------------------------------
	// Dense BLAS Level 2
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void Dot(RealT* const __restrict y, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols, const std::size_t ldA,
							  const RealT* const __restrict x, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::Dot<ProviderT>(y, A, nRows, nCols, ldA, x, opA, alpha, beta);
		else
			device::Dot<ProviderT>(y, A, nRows, nCols, ldA, x, opA, alpha, beta);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void BatchedDot(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const std::size_t strideB,
									 const RealT* const __restrict C, const std::size_t strideC, const std::size_t nRowsB, const std::size_t nColsB, const std::size_t nCubes,
									 const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::BatchedDot<ProviderT>(A, ldA, B, ldB, strideB, C, strideC, nRowsB, nColsB, nCubes, opB, alpha, beta);
		else
			device::BatchedDot<ProviderT>(A, ldA, B, ldB, strideB, C, strideC, nRowsB, nColsB, nCubes, opB, alpha, beta);
	}

	// ------------------------------------------------------------------------
	// Dense BLAS Level 3
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void SubMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const RealT* const __restrict C,
									  const std::size_t ldC, const std::size_t m, const std::size_t kDim, const std::size_t n, const MatrixOperation opB, const MatrixOperation opC,
									  const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::SubMultiply<ProviderT>(A, ldA, B, ldB, C, ldC, m, kDim, n, opB, opC, alpha, beta);
		else
			device::SubMultiply<ProviderT>(A, ldA, B, ldB, C, ldC, m, kDim, n, opB, opC, alpha, beta);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void BatchedMultiply(RealT* const __restrict A, const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict B, const std::size_t ldB,
										  const std::size_t strideB, const RealT* const __restrict C, const std::size_t ldC, const std::size_t strideC, const std::size_t m,
										  const std::size_t n, const std::size_t kDim, const std::size_t nCubes, const MatrixOperation opB, const MatrixOperation opC,
										  const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::BatchedMultiply<ProviderT>(A, ldA, strideA, B, ldB, strideB, C, ldC, strideC, m, n, kDim, nCubes, opB, opC, alpha, beta);
		else
			device::BatchedMultiply<ProviderT>(A, ldA, strideA, B, ldB, strideB, C, ldC, strideC, m, n, kDim, nCubes, opB, opC, alpha, beta);
	}

	// ------------------------------------------------------------------------
	// Dense BLAS Extensions
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void AddEqualMatrix(RealT* const __restrict A, const RealT* const __restrict B, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA,
										 const std::size_t ldB, const MatrixOperation opA, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::AddEqualMatrix<ProviderT>(A, B, nRowsA, nColsA, ldA, ldB, opA, opB, alpha, beta);
		else
			device::AddEqualMatrix<ProviderT>(A, B, nRowsA, nColsA, ldA, ldB, opA, opB, alpha, beta);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void ScaleColumns(RealT* const __restrict z, const RealT* const __restrict alpha, const std::size_t nRows, const std::size_t nCols,
									   const std::size_t ldZ) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::ScaleColumns<ProviderT>(z, alpha, nRows, nCols, ldZ);
		else
			device::ScaleColumns<ProviderT>(z, alpha, nRows, nCols, ldZ);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict res, const RealT* const __restrict lhs, const RealT* const __restrict rhs, const std::size_t count,
										  const RealT alpha) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::HadamardProduct<ProviderT>(res, lhs, rhs, count, alpha);
		else
			device::HadamardProduct<ProviderT>(res, lhs, rhs, count, alpha);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict lhs, const RealT* const __restrict rhs, const std::size_t count, const RealT alpha) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::HadamardProduct<ProviderT>(lhs, rhs, count, alpha);
		else
			device::HadamardProduct<ProviderT>(lhs, rhs, count, alpha);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void KroneckerProduct(RealT* const __restrict A, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t nRows,
										   const std::size_t nCols, const std::size_t ldA, const RealT alpha) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::KroneckerProduct<ProviderT>(A, x, y, nRows, nCols, ldA, alpha);
		else
			device::KroneckerProduct<ProviderT>(A, x, y, nRows, nCols, ldA, alpha);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void BatchedTransposedKroneckerProduct(RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes,
															const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict x, const std::size_t ldX,
															const RealT* const __restrict y, const std::size_t ldY, const RealT alpha) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::BatchedTransposedKroneckerProduct<ProviderT>(A, nRows, nCols, nCubes, ldA, strideA, x, ldX, y, ldY, alpha);
		else
			device::BatchedTransposedKroneckerProduct<ProviderT>(A, nRows, nCols, nCubes, ldA, x, ldX, y, ldY, alpha);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void ColumnWiseArgAbsMin(int* const __restrict argMin, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
											  const std::size_t ldA) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::ColumnWiseArgAbsMin<ProviderT>(argMin, A, nRows, nCols, ldA);
		else
			device::ColumnWiseArgAbsMin<ProviderT>(argMin, A, nRows, nCols, ldA);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void ColumnWiseArgAbsMax(int* const __restrict argMax, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
											  const std::size_t ldA) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::ColumnWiseArgAbsMax<ProviderT>(argMax, A, nRows, nCols, ldA);
		else
			device::ColumnWiseArgAbsMax<ProviderT>(argMax, A, nRows, nCols, ldA);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void Transpose(RealT* const __restrict out, const RealT* const __restrict in, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
									const std::size_t ldIn) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::Transpose<ProviderT>(out, in, nRows, nCols, ldOut, ldIn);
		else
			device::Transpose<ProviderT>(out, in, nRows, nCols, ldOut, ldIn);
	}

	// ------------------------------------------------------------------------
	// Dense LAPACK
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool LuFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, int* const __restrict pivot) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::LuFactorization<ProviderT>(A, nRows, ldA, pivot);
		else
			return device::LuFactorization<ProviderT>(A, nRows, ldA, pivot);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool LuSolve(const RealT* const __restrict luFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
												const std::size_t nColsRhs, const std::size_t ldRhs, const int* const __restrict pivot, const MatrixOperation opA) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::LuSolve<ProviderT>(luFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, pivot, opA);
		else
			return device::LuSolve<ProviderT>(luFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, pivot, opA);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool QrFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict tau,
														std::uintptr_t& workPtr, std::size_t& workSize) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::QrFactorization<ProviderT>(A, nRows, ldA, tau);
		else
			return device::QrFactorization<ProviderT>(A, nRows, ldA, tau, workPtr, workSize);
	}

	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool QrSolve(const RealT* const __restrict qrFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
												const std::size_t nColsRhs, const std::size_t ldRhs, const RealT* const __restrict tau, const std::uintptr_t workPtr,
												const std::size_t workSize, const MatrixOperation opA) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::QrSolve<ProviderT>(qrFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, tau, opA);
		else
			return device::QrSolve<ProviderT>(qrFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, tau, workPtr, workSize, opA);
	}

	// ------------------------------------------------------------------------
	// Sparse BLAS Level 1
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void SparseAddEqual(RealT* const __restrict z, const std::size_t sizeZ, const RealT* const __restrict xValues, const int* const __restrict xIndices,
										 const std::size_t nnz, const RealT alpha) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::SparseAddEqual<ProviderT>(z, xValues, xIndices, nnz, alpha);
		else
			device::SparseAddEqual<ProviderT>(z, sizeZ, xValues, xIndices, nnz, alpha);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void AllocateCsrHandle(std::uintptr_t& csrHandle, RealT* const values, int* const colIndices, int* const rowPtr, const std::size_t nRows,
											const std::size_t nCols, const std::size_t nnz) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::AllocateCsrHandle<ProviderT>(csrHandle, values, colIndices, rowPtr, nRows, nCols);
		else
			device::AllocateCsrHandle<ProviderT>(csrHandle, values, colIndices, rowPtr, nRows, nCols, nnz);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void FreeCsrHandle(std::uintptr_t& csrHandle) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::FreeCsrHandle<ProviderT>(csrHandle);
		else
			device::FreeCsrHandle<ProviderT, RealT>(csrHandle);
	}

	// ------------------------------------------------------------------------
	// Sparse BLAS Level 2
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void SparseDot(RealT* const __restrict y, const std::size_t sizeY, const std::uintptr_t csrHandle, const RealT* const __restrict values,
									const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRows, const std::size_t nCols,
									const std::size_t nnz, const RealT* const __restrict x, const std::size_t sizeX, std::uintptr_t& workPtr, std::size_t& workSize,
									const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::SparseDot<ProviderT>(y, values, colIndices, rowPtr, nRows, nCols, x, opA, alpha, beta);
		else
			device::SparseDot<ProviderT>(y, sizeY, csrHandle, values, colIndices, rowPtr, nRows, nCols, nnz, x, sizeX, workPtr, workSize, opA, alpha, beta);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void BatchedSparseDot(RealT* const __restrict y, const std::size_t ldY, const std::size_t nRowsY, const RealT* const __restrict values,
										   const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRowsA, const std::size_t nColsA,
										   const std::size_t nnzPerCube, const std::size_t nCubes, const RealT* const __restrict x, const std::size_t ldX, const std::size_t nRowsX,
										   const std::size_t strideRowsA, const std::size_t strideValuesA, const std::size_t strideX, const MatrixOperation opB, const RealT alpha,
										   const RealT beta) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::BatchedSparseDot<ProviderT>(y, ldY, values, colIndices, rowPtr, nRowsA, nColsA, nCubes, x, ldX, strideRowsA, strideValuesA, strideX, opB, alpha, beta);
		else
			device::BatchedSparseDot<ProviderT>(y, ldY, nRowsY, values, colIndices, rowPtr, nRowsA, nColsA, nnzPerCube, nCubes, x, ldX, nRowsX, strideRowsA, strideValuesA,
												strideX, opB, alpha, beta);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void TridiagonalDot(RealT* const __restrict y, const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
										 const RealT* const __restrict x, const std::size_t n, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::TridiagonalDot<ProviderT>(y, lower, diag, upper, x, n, opA, alpha, beta);
		else
			device::TridiagonalDot<ProviderT>(y, lower, diag, upper, x, n, opA, alpha, beta);
	}

	// ------------------------------------------------------------------------
	// Sparse BLAS Level 3
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void SparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::uintptr_t csrHandle,
										 const RealT* const __restrict values, const int* const __restrict colIndices, const int* const __restrict rowPtr,
										 const std::size_t nRowsB, const std::size_t nColsB, const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC,
										 const std::size_t ldC, std::uintptr_t& workPtr, std::size_t& workSize, const bool preprocess, const MatrixOperation opB,
										 const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::SparseMultiply<ProviderT>(A, ldA, values, colIndices, rowPtr, nRowsB, nColsB, C, ldC, nColsC, opB, alpha, beta);
		else
			device::SparseMultiply<ProviderT>(A, nRowsA, nColsA, ldA, csrHandle, C, nRowsC, nColsC, ldC, workPtr, workSize, preprocess, opB, alpha, beta);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void BatchedSparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::size_t strideA,
												const std::size_t nCubes, const std::uintptr_t csrHandle, const RealT* const __restrict values,
												const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRowsB, const std::size_t nColsB,
												const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC, const std::size_t ldC,
												const std::size_t strideC, const std::size_t nCubesC, std::uintptr_t& workPtr, std::size_t& workSize, const bool preprocess,
												const std::size_t strideRowsB, const std::size_t strideValuesB, const MatrixOperation opB, const RealT alpha,
												const RealT beta) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::BatchedSparseMultiply<ProviderT>(A, ldA, strideA, values, colIndices, rowPtr, nRowsB, nColsB, nCubes, C, ldC, strideC, nColsC, strideRowsB, strideValuesB, opB,
												   alpha, beta);
		else
			device::BatchedSparseMultiply<ProviderT>(A, nRowsA, nColsA, ldA, nCubes, csrHandle, C, nRowsC, nColsC, ldC, nCubesC, workPtr, workSize, preprocess, strideRowsB,
													 strideValuesB, strideC, opB, alpha, beta);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void TridiagonalMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict lower, const RealT* const __restrict diag,
											  const RealT* const __restrict upper, const RealT* const __restrict C, const std::size_t ldC, const std::size_t nRows,
											  const std::size_t nCols, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::TridiagonalMultiply<ProviderT>(A, ldA, lower, diag, upper, C, ldC, nRows, nCols, opB, alpha, beta);
		else
			device::TridiagonalMultiply<ProviderT>(A, ldA, lower, diag, upper, C, ldC, nRows, nCols, opB, alpha, beta);
	}

	// ------------------------------------------------------------------------
	// Sparse LAPACK
	// ------------------------------------------------------------------------

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void ThomasAlgorithm(RealT* const __restrict out, const std::size_t ldOut, const RealT* const __restrict lower, const RealT* const __restrict diag,
										  const RealT* const __restrict upper, const RealT* const __restrict rhs, const std::size_t ldRhs, RealT* const __restrict workBuffer,
										  const std::size_t nRows, const std::size_t nCols, const MatrixOperation opB) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::ThomasAlgorithm<ProviderT>(out, ldOut, lower, diag, upper, rhs, ldRhs, workBuffer, nRows, nCols, opB);
		else
			device::ThomasAlgorithm<ProviderT>(out, ldOut, lower, diag, upper, rhs, ldRhs, workBuffer, nRows, nCols, opB);
	}

	template<Provider ProviderT, typename RealT>
	LA_ALWAYS_INLINE void BatchedTridiagonalSolver(RealT* const __restrict out, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
												   const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
												   std::uintptr_t& workPtr, std::size_t& workSize, const MatrixOperation opB) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			host::BatchedTridiagonalSolver<ProviderT>(out, nRows, nCols, ldOut, lower, diag, upper, opB);
		else
			device::BatchedTridiagonalSolver<ProviderT>(out, nRows, nCols, ldOut, lower, diag, upper, workPtr, workSize, opB);
	}
	template<Provider ProviderT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool SparseQrSolve(const RealT* const __restrict values, const int* const __restrict colIndices, const int* const __restrict rowPtr,
													  const std::size_t nRows, const std::size_t nnz, const RealT* const __restrict b, const std::size_t nCols,
													  const std::size_t ldB, RealT* const __restrict x, const std::size_t ldX) noexcept
	{
		if constexpr (OnHost<ProviderT>())
			return host::SparseQrSolve<ProviderT>(values, colIndices, rowPtr, nRows, nnz, b, nCols, ldB, x, ldX);
		else
			return device::SparseQrSolve<ProviderT>(values, colIndices, rowPtr, nRows, nnz, b, nCols, ldB, x, ldX);
	}
}	 // namespace la::routines
