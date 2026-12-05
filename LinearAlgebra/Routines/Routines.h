#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Enums/MemoryDomain.h"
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

	template<MemoryDomain DomainT, typename T>
	LA_ALWAYS_INLINE void Alloc(T*& ptr, const std::size_t count) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::Alloc<DomainT>(ptr, count);
		else
			device::Alloc<DomainT>(ptr, count);
	}

	template<MemoryDomain DomainT, typename T>
	LA_ALWAYS_INLINE void Free(T*& ptr) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::Free<DomainT>(ptr);
		else
			device::Free<DomainT>(ptr);
	}

	// ------------------------------------------------------------------------
	// Initializers
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Copy(RealT* const __restrict dest, const RealT* const __restrict source, const std::size_t count) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::Copy<DomainT>(dest, source, count);
		else
			device::Copy<DomainT>(dest, source, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Zero(RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::Zero<DomainT>(data, count);
		else
			device::Fill<DomainT>(data, RealT(0), count);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Fill(RealT* const __restrict data, const RealT value, const std::size_t count) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::Fill<DomainT>(data, value, count);
		else
			device::Fill<DomainT>(data, value, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Reciprocal(RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::Reciprocal<DomainT>(data, count);
		else
			device::Reciprocal<DomainT>(data, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void LinSpace(RealT* const __restrict data, const RealT x0, const RealT x1, const std::size_t count) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::LinSpace<DomainT>(data, x0, x1, count);
		else
			device::LinSpace<DomainT>(data, x0, x1, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Eye(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::Eye<DomainT>(data, nRows, nCols, ld);
		else
			device::Eye<DomainT>(data, nRows, nCols, ld);
	}

	// ------------------------------------------------------------------------
	// Random
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandUniform(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::RandUniform<DomainT>(data, count, seed);
		else
			device::RandUniform<DomainT>(data, count, seed);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandNormal(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::RandNormal<DomainT>(data, count, seed);
		else
			device::RandNormal<DomainT>(data, count, seed);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffle(RealT* const __restrict data, const std::size_t count, const unsigned seed) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::RandShuffle<DomainT>(data, count, seed);
		else
			device::RandShuffle<DomainT>(data, count, seed);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandShufflePair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t count, const unsigned seed) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::RandShufflePair<DomainT>(data1, data2, count, seed);
		else
			device::RandShufflePair<DomainT>(data1, data2, count, seed);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffleColumns(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld, const unsigned seed) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::RandShuffleColumns<DomainT>(data, nRows, nCols, ld, seed);
		else
			device::RandShuffleColumns<DomainT>(data, nRows, nCols, ld, seed);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void RandShuffleColumnsPair(RealT* const __restrict data1, RealT* const __restrict data2, const std::size_t nRows1, const std::size_t nRows2,
												 const std::size_t nCols, const std::size_t ld1, const std::size_t ld2, const unsigned seed) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::RandShuffleColumnsPair<DomainT>(data1, data2, nRows1, nRows2, nCols, ld1, ld2, seed);
		else
			device::RandShuffleColumnsPair<DomainT>(data1, data2, nRows1, nRows2, nCols, ld1, ld2, seed);
	}

	// ------------------------------------------------------------------------
	// Reductions & Extensions
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Sum(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::Sum<DomainT>(data, count);
		else
			return device::Sum<DomainT>(data, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Min(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::Min<DomainT>(data, count);
		else
			return device::Min<DomainT>(data, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Max(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::Max<DomainT>(data, count);
		else
			return device::Max<DomainT>(data, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsMin(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::AbsMin<DomainT>(data, count);
		else
			return device::AbsMin<DomainT>(data, count);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsMax(const RealT* const __restrict data, const std::size_t count) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::AbsMax<DomainT>(data, count);
		else
			return device::AbsMax<DomainT>(data, count);
	}

	// ------------------------------------------------------------------------
	// Dense BLAS Level 1
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void AddEqual(RealT* const __restrict z, const RealT* const __restrict x, const std::size_t count, const std::size_t strideZ, const std::size_t strideX,
								   const RealT alpha) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::AddEqual<DomainT>(z, x, count, strideZ, strideX, alpha);
		else
			device::AddEqual<DomainT>(z, x, count, strideZ, strideX, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Scale(RealT* const __restrict z, const std::size_t count, const std::size_t strideZ, const RealT alpha) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::Scale<DomainT>(z, count, strideZ, alpha);
		else
			device::Scale<DomainT>(z, count, strideZ, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE int ArgAbsMin(const RealT* const __restrict data, const std::size_t count, const std::size_t stride = 1) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::ArgAbsMin<DomainT>(data, count, stride);
		else
			return device::ArgAbsMin<DomainT>(data, count, stride);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE int ArgAbsMax(const RealT* const __restrict data, const std::size_t count, const std::size_t stride = 1) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::ArgAbsMax<DomainT>(data, count, stride);
		else
			return device::ArgAbsMax<DomainT>(data, count, stride);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT Dot(const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t count, const std::size_t strideX = 1,
											 const std::size_t strideY = 1) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::Dot<DomainT>(x, y, count, strideX, strideY);
		else
			return device::Dot<DomainT>(x, y, count, strideX, strideY);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT AbsoluteSum(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::AbsoluteSum<DomainT>(x, count, strideX);
		else
			return device::AbsoluteSum<DomainT>(x, count, strideX);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE RealT EuclideanNorm(const RealT* const __restrict x, const std::size_t count, const std::size_t strideX = 1) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::EuclideanNorm<DomainT>(x, count, strideX);
		else
			return device::EuclideanNorm<DomainT>(x, count, strideX);
	}

	// ------------------------------------------------------------------------
	// Dense BLAS Level 2
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Dot(RealT* const __restrict y, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols, const std::size_t ldA,
							  const RealT* const __restrict x, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::Dot<DomainT>(y, A, nRows, nCols, ldA, x, opA, alpha, beta);
		else
			device::Dot<DomainT>(y, A, nRows, nCols, ldA, x, opA, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedDot(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const std::size_t strideB,
									 const RealT* const __restrict C, const std::size_t strideC, const std::size_t nRowsB, const std::size_t nColsB, const std::size_t nCubes,
									 const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::BatchedDot<DomainT>(A, ldA, B, ldB, strideB, C, strideC, nRowsB, nColsB, nCubes, opB, alpha, beta);
		else
			device::BatchedDot<DomainT>(A, ldA, B, ldB, strideB, C, strideC, nRowsB, nColsB, nCubes, opB, alpha, beta);
	}

	// ------------------------------------------------------------------------
	// Dense BLAS Level 3
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void SubMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict B, const std::size_t ldB, const RealT* const __restrict C,
									  const std::size_t ldC, const std::size_t m, const std::size_t kDim, const std::size_t n, const MatrixOperation opB, const MatrixOperation opC,
									  const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::SubMultiply<DomainT>(A, ldA, B, ldB, C, ldC, m, kDim, n, opB, opC, alpha, beta);
		else
			device::SubMultiply<DomainT>(A, ldA, B, ldB, C, ldC, m, kDim, n, opB, opC, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedMultiply(RealT* const __restrict A, const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict B, const std::size_t ldB,
										  const std::size_t strideB, const RealT* const __restrict C, const std::size_t ldC, const std::size_t strideC, const std::size_t m,
										  const std::size_t n, const std::size_t kDim, const std::size_t nCubes, const MatrixOperation opB, const MatrixOperation opC,
										  const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::BatchedMultiply<DomainT>(A, ldA, strideA, B, ldB, strideB, C, ldC, strideC, m, n, kDim, nCubes, opB, opC, alpha, beta);
		else
			device::BatchedMultiply<DomainT>(A, ldA, strideA, B, ldB, strideB, C, ldC, strideC, m, n, kDim, nCubes, opB, opC, alpha, beta);
	}

	// ------------------------------------------------------------------------
	// Dense BLAS Extensions
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void AddEqualMatrix(RealT* const __restrict A, const RealT* const __restrict B, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA,
										 const std::size_t ldB, const MatrixOperation opA, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::AddEqualMatrix<DomainT>(A, B, nRowsA, nColsA, ldA, ldB, opA, opB, alpha, beta);
		else
			device::AddEqualMatrix<DomainT>(A, B, nRowsA, nColsA, ldA, ldB, opA, opB, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void ScaleColumns(RealT* const __restrict z, const RealT* const __restrict alpha, const std::size_t nRows, const std::size_t nCols,
									   const std::size_t ldZ) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::ScaleColumns<DomainT>(z, alpha, nRows, nCols, ldZ);
		else
			device::ScaleColumns<DomainT>(z, alpha, nRows, nCols, ldZ);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict res, const RealT* const __restrict lhs, const RealT* const __restrict rhs, const std::size_t count,
										  const RealT alpha) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::HadamardProduct<DomainT>(res, lhs, rhs, count, alpha);
		else
			device::HadamardProduct<DomainT>(res, lhs, rhs, count, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void HadamardProduct(RealT* const __restrict lhs, const RealT* const __restrict rhs, const std::size_t count, const RealT alpha) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::HadamardProduct<DomainT>(lhs, rhs, count, alpha);
		else
			device::HadamardProduct<DomainT>(lhs, rhs, count, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void KroneckerProduct(RealT* const __restrict A, const RealT* const __restrict x, const RealT* const __restrict y, const std::size_t nRows,
										   const std::size_t nCols, const std::size_t ldA, const RealT alpha) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::KroneckerProduct<DomainT>(A, x, y, nRows, nCols, ldA, alpha);
		else
			device::KroneckerProduct<DomainT>(A, x, y, nRows, nCols, ldA, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedTransposedKroneckerProduct(RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes,
															const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict x, const std::size_t ldX,
															const RealT* const __restrict y, const std::size_t ldY, const RealT alpha) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::BatchedTransposedKroneckerProduct<DomainT>(A, nRows, nCols, nCubes, ldA, strideA, x, ldX, y, ldY, alpha);
		else
			device::BatchedTransposedKroneckerProduct<DomainT>(A, nRows, nCols, nCubes, ldA, x, ldX, y, ldY, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void ColumnWiseArgAbsMin(int* const __restrict argMin, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
											  const std::size_t ldA) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::ColumnWiseArgAbsMin<DomainT>(argMin, A, nRows, nCols, ldA);
		else
			device::ColumnWiseArgAbsMin<DomainT>(argMin, A, nRows, nCols, ldA);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void ColumnWiseArgAbsMax(int* const __restrict argMax, const RealT* const __restrict A, const std::size_t nRows, const std::size_t nCols,
											  const std::size_t ldA) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::ColumnWiseArgAbsMax<DomainT>(argMax, A, nRows, nCols, ldA);
		else
			device::ColumnWiseArgAbsMax<DomainT>(argMax, A, nRows, nCols, ldA);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void Transpose(RealT* const __restrict out, const RealT* const __restrict in, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
									const std::size_t ldIn) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::Transpose<DomainT>(out, in, nRows, nCols, ldOut, ldIn);
		else
			device::Transpose<DomainT>(out, in, nRows, nCols, ldOut, ldIn);
	}

	// ------------------------------------------------------------------------
	// Dense LAPACK
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool LuFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, int* const __restrict pivot) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::LuFactorization<DomainT>(A, nRows, ldA, pivot);
		else
			return device::LuFactorization<DomainT>(A, nRows, ldA, pivot);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool LuSolve(const RealT* const __restrict luFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
												const std::size_t nColsRhs, const std::size_t ldRhs, const int* const __restrict pivot, const MatrixOperation opA) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::LuSolve<DomainT>(luFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, pivot, opA);
		else
			return device::LuSolve<DomainT>(luFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, pivot, opA);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool QrFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict tau,
														std::uintptr_t& workPtr, std::size_t& workSize) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::QrFactorization<DomainT>(A, nRows, ldA, tau);
		else
			return device::QrFactorization<DomainT>(A, nRows, ldA, tau, workPtr, workSize);
	}

	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool QrSolve(const RealT* const __restrict qrFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
												const std::size_t nColsRhs, const std::size_t ldRhs, const RealT* const __restrict tau, const std::uintptr_t workPtr,
												const std::size_t workSize, const MatrixOperation opA) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::QrSolve<DomainT>(qrFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, tau, opA);
		else
			return device::QrSolve<DomainT>(qrFactorization, nRows, ldA, rhs, nColsRhs, ldRhs, tau, workPtr, workSize, opA);
	}

	// ------------------------------------------------------------------------
	// Sparse BLAS Level 1
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void SparseAddEqual(RealT* const __restrict z, const std::size_t sizeZ, const RealT* const __restrict xValues, const int* const __restrict xIndices,
										 const std::size_t nnz, const RealT alpha) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::SparseAddEqual<DomainT>(z, xValues, xIndices, nnz, alpha);
		else
			device::SparseAddEqual<DomainT>(z, sizeZ, xValues, xIndices, nnz, alpha);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void AllocateCsrHandle(std::uintptr_t& csrHandle, RealT* const values, int* const colIndices, int* const rowPtr, const std::size_t nRows,
											const std::size_t nCols, const std::size_t nnz) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::AllocateCsrHandle<DomainT>(csrHandle, values, colIndices, rowPtr, nRows, nCols);
		else
			device::AllocateCsrHandle<DomainT>(csrHandle, values, colIndices, rowPtr, nRows, nCols, nnz);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void FreeCsrHandle(std::uintptr_t& csrHandle) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::FreeCsrHandle<DomainT>(csrHandle);
		else
			device::FreeCsrHandle<DomainT, RealT>(csrHandle);
	}

	// ------------------------------------------------------------------------
	// Sparse BLAS Level 2
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void SparseDot(RealT* const __restrict y, const std::size_t sizeY, const std::uintptr_t csrHandle, const RealT* const __restrict values,
									const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRows, const std::size_t nCols,
									const std::size_t nnz, const RealT* const __restrict x, const std::size_t sizeX, std::uintptr_t& workPtr, std::size_t& workSize,
									const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::SparseDot<DomainT>(y, values, colIndices, rowPtr, nRows, nCols, x, opA, alpha, beta);
		else
			device::SparseDot<DomainT>(y, sizeY, csrHandle, values, colIndices, rowPtr, nRows, nCols, nnz, x, sizeX, workPtr, workSize, opA, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedSparseDot(RealT* const __restrict y, const std::size_t ldY, const std::size_t nRowsY, const RealT* const __restrict values,
										   const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRowsA, const std::size_t nColsA,
										   const std::size_t nnzPerCube, const std::size_t nCubes, const RealT* const __restrict x, const std::size_t ldX, const std::size_t nRowsX,
										   const std::size_t strideRowsA, const std::size_t strideValuesA, const std::size_t strideX, const MatrixOperation opB, const RealT alpha,
										   const RealT beta) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::BatchedSparseDot<DomainT>(y, ldY, values, colIndices, rowPtr, nRowsA, nColsA, nCubes, x, ldX, strideRowsA, strideValuesA, strideX, opB, alpha, beta);
		else
			device::BatchedSparseDot<DomainT>(y, ldY, nRowsY, values, colIndices, rowPtr, nRowsA, nColsA, nnzPerCube, nCubes, x, ldX, nRowsX, strideRowsA, strideValuesA,
												strideX, opB, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void TridiagonalDot(RealT* const __restrict y, const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
										 const RealT* const __restrict x, const std::size_t n, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::TridiagonalDot<DomainT>(y, lower, diag, upper, x, n, opA, alpha, beta);
		else
			device::TridiagonalDot<DomainT>(y, lower, diag, upper, x, n, opA, alpha, beta);
	}

	// ------------------------------------------------------------------------
	// Sparse BLAS Level 3
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void SparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::uintptr_t csrHandle,
										 const RealT* const __restrict values, const int* const __restrict colIndices, const int* const __restrict rowPtr,
										 const std::size_t nRowsB, const std::size_t nColsB, const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC,
										 const std::size_t ldC, std::uintptr_t& workPtr, std::size_t& workSize, const bool preprocess, const MatrixOperation opB,
										 const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::SparseMultiply<DomainT>(A, ldA, values, colIndices, rowPtr, nRowsB, nColsB, C, ldC, nColsC, opB, alpha, beta);
		else
			device::SparseMultiply<DomainT>(A, nRowsA, nColsA, ldA, csrHandle, C, nRowsC, nColsC, ldC, workPtr, workSize, preprocess, opB, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedSparseMultiply(RealT* const __restrict A, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t ldA, const std::size_t strideA,
												const std::size_t nCubes, const std::uintptr_t csrHandle, const RealT* const __restrict values,
												const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRowsB, const std::size_t nColsB,
												const RealT* const __restrict C, const std::size_t nRowsC, const std::size_t nColsC, const std::size_t ldC,
												const std::size_t strideC, const std::size_t nCubesC, std::uintptr_t& workPtr, std::size_t& workSize, const bool preprocess,
												const std::size_t strideRowsB, const std::size_t strideValuesB, const MatrixOperation opB, const RealT alpha,
												const RealT beta) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::BatchedSparseMultiply<DomainT>(A, ldA, strideA, values, colIndices, rowPtr, nRowsB, nColsB, nCubes, C, ldC, strideC, nColsC, strideRowsB, strideValuesB, opB,
												   alpha, beta);
		else
			device::BatchedSparseMultiply<DomainT>(A, nRowsA, nColsA, ldA, nCubes, csrHandle, C, nRowsC, nColsC, ldC, nCubesC, workPtr, workSize, preprocess, strideRowsB,
													 strideValuesB, strideC, opB, alpha, beta);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void TridiagonalMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict lower, const RealT* const __restrict diag,
											  const RealT* const __restrict upper, const RealT* const __restrict C, const std::size_t ldC, const std::size_t nRows,
											  const std::size_t nCols, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::TridiagonalMultiply<DomainT>(A, ldA, lower, diag, upper, C, ldC, nRows, nCols, opB, alpha, beta);
		else
			device::TridiagonalMultiply<DomainT>(A, ldA, lower, diag, upper, C, ldC, nRows, nCols, opB, alpha, beta);
	}

	// ------------------------------------------------------------------------
	// Sparse LAPACK
	// ------------------------------------------------------------------------

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void ThomasAlgorithm(RealT* const __restrict out, const std::size_t ldOut, const RealT* const __restrict lower, const RealT* const __restrict diag,
										  const RealT* const __restrict upper, const RealT* const __restrict rhs, const std::size_t ldRhs, RealT* const __restrict workBuffer,
										  const std::size_t nRows, const std::size_t nCols, const MatrixOperation opB) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::ThomasAlgorithm<DomainT>(out, ldOut, lower, diag, upper, rhs, ldRhs, workBuffer, nRows, nCols, opB);
		else
			device::ThomasAlgorithm<DomainT>(out, ldOut, lower, diag, upper, rhs, ldRhs, workBuffer, nRows, nCols, opB);
	}

	template<MemoryDomain DomainT, typename RealT>
	LA_ALWAYS_INLINE void BatchedTridiagonalSolver(RealT* const __restrict out, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
												   const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
												   std::uintptr_t& workPtr, std::size_t& workSize, const MatrixOperation opB) noexcept
	{
		if constexpr (OnHost<DomainT>())
			host::BatchedTridiagonalSolver<DomainT>(out, nRows, nCols, ldOut, lower, diag, upper, opB);
		else
			device::BatchedTridiagonalSolver<DomainT>(out, nRows, nCols, ldOut, lower, diag, upper, workPtr, workSize, opB);
	}
	template<MemoryDomain DomainT, typename RealT>
	[[nodiscard]] LA_ALWAYS_INLINE bool SparseQrSolve(const RealT* const __restrict values, const int* const __restrict colIndices, const int* const __restrict rowPtr,
													  const std::size_t nRows, const std::size_t nnz, const RealT* const __restrict b, const std::size_t nCols,
													  const std::size_t ldB, RealT* const __restrict x, const std::size_t ldX) noexcept
	{
		if constexpr (OnHost<DomainT>())
			return host::SparseQrSolve<DomainT>(values, colIndices, rowPtr, nRows, nnz, b, nCols, ldB, x, ldX);
		else
			return device::SparseQrSolve<DomainT>(values, colIndices, rowPtr, nRows, nnz, b, nCols, ldB, x, ldX);
	}
}	 // namespace la::routines
