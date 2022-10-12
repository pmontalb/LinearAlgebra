
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"

#include "Routines/Vendors/MklWrappers.h"
#include "Routines/Vendors/OpenBlasWrappers.h"
#include "Routines/Vendors/AtlasWrappers.h"
#include "Routines/Vendors/BlasLapackWrappers.h"

#include "Assert.h"

#include <algorithm>

namespace la::routines::host
{
#define INVOKE_PROVIDER_FUNCTION(FUNCTION, ...)                                                                                                                                                        \
	if constexpr (ProviderT == Provider::Mkl)                                                                                                                                                          \
		return la::routines::mkl::FUNCTION(__VA_ARGS__);                                                                                                                                                      \
	else if constexpr (ProviderT == Provider::BlasLapack)                                                                                                                                              \
		return la::routines::blas_lapack::FUNCTION(__VA_ARGS__);                                                                                                                                              \
	else if constexpr (ProviderT == Provider::OpenBlas)                                                                                                                                                \
		return la::routines::open_blas::FUNCTION(__VA_ARGS__);                                                                                                                                                \
	else if constexpr (ProviderT == Provider::Atlas)                                                                                                                                                \
		return la::routines::atlas::FUNCTION(__VA_ARGS__);                                                                                                                                                \
	else                                                                                                                                                                                               \
		StaticAssertFail<ProviderT>()

	// Dense
	template<Provider ProviderT, MathDomain DomainT>
	inline void Add(buffer::MemoryBuffer<ProviderT, DomainT>& z, const buffer::MemoryBuffer<ProviderT, DomainT>& x, const buffer::MemoryBuffer<ProviderT, DomainT>& y,
					const typename DomainTraits<DomainT>::Type alpha)
	{
		static_assert(OnHost<ProviderT>());

		assert(z.pointer != 0);
		assert(x.pointer != 0);
		assert(y.pointer != 0);
		assert(z.size == x.size);
		assert(z.size == y.size);

		if constexpr (DomainT == MathDomain::Int)
		{
			auto* zPointer = z.GetPointer();
			auto* xPointer = x.GetPointer();
			auto* yPointer = y.GetPointer();

			std::transform(xPointer, xPointer + x.size, yPointer, zPointer, [alpha](const auto a, const auto b) { return a * alpha + b; });
			return;
		}
		else
		{
			INVOKE_PROVIDER_FUNCTION(Add, z, x, y, alpha);
		}
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void AddEqual(buffer::MemoryBuffer<ProviderT, DomainT>& z, const buffer::MemoryBuffer<ProviderT, DomainT>& x, const typename DomainTraits<DomainT>::Type alpha)
	{
		static_assert(OnHost<ProviderT>());

		assert(z.pointer != 0);
		assert(x.pointer != 0);
		assert(z.size == x.size);

		if constexpr (DomainT == MathDomain::Int)
		{
			auto* zPointer = z.GetPointer();
			auto* xPointer = x.GetPointer();

			std::transform(xPointer, xPointer + x.size, zPointer, zPointer, [alpha](const auto a, const auto b) { return a * alpha + b; });
			return;
		}
		else
		{
			INVOKE_PROVIDER_FUNCTION(AddEqual, z, x, alpha);
		}
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void AddEqualMatrix(buffer::MemoryTile<ProviderT, DomainT>& A, const buffer::MemoryTile<ProviderT, DomainT>& B, const MatrixOperation opA, const MatrixOperation opB,
							   const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta)
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(B.pointer != 0);
		assert(A.nRows != B.nRows);
		assert(A.nCols != B.nCols);

		INVOKE_PROVIDER_FUNCTION(AddEqual, A, B, opA, opB, alpha, beta);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void Scale(buffer::MemoryBuffer<ProviderT, DomainT>& z, const typename DomainTraits<DomainT>::Type alpha)
	{
		static_assert(OnHost<ProviderT>());

		if constexpr (DomainT == MathDomain::Int)
		{
			auto* zPointer = z.GetPointer();

			std::transform(zPointer, zPointer + z.size, [alpha](const auto x) { return x * alpha; });
			return;
		}
		else
		{
			INVOKE_PROVIDER_FUNCTION(Scale, z, alpha);
		}
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void ScaleColumns(buffer::MemoryTile<ProviderT, DomainT>& z, const buffer::MemoryBuffer<ProviderT, DomainT>& alpha)
	{
		static_assert(OnHost<ProviderT>());

		assert(z.pointer != 0);
		assert(alpha.pointer != 0);
		assert(z.nCols == alpha.size);

		INVOKE_PROVIDER_FUNCTION(ScaleColumns, z, alpha);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void ElementWiseProduct(buffer::MemoryBuffer<ProviderT, DomainT>& z, const buffer::MemoryBuffer<ProviderT, DomainT>& x, const buffer::MemoryBuffer<ProviderT, DomainT>& y,
								   const typename DomainTraits<DomainT>::Type alpha)
	{
		static_assert(OnHost<ProviderT>());

		assert(z.pointer != 0);
		assert(x.pointer != 0);
		assert(y.pointer != 0);
		assert(z.size == x.size);
		assert(z.size == y.size);

		if constexpr (DomainT == MathDomain::Int || ProviderT != Provider::Mkl)
		{
			auto* zPointer = z.GetPointer();
			auto* xPointer = x.GetPointer();
			auto* yPointer = y.GetPointer();

			std::transform(xPointer, xPointer + x.size, yPointer, zPointer, [alpha](const auto a, const auto b) { return a * b * alpha; });
			return;
		}
		else
		{
			static_assert(ProviderT == Provider::Mkl);
			la::routines::mkl::ElementwiseProduct(z, x, y, alpha);
		}
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void SubMultiply(buffer::MemoryTile<ProviderT, DomainT>& A, const buffer::MemoryTile<ProviderT, DomainT>& B, const buffer::MemoryTile<ProviderT, DomainT>& C, const std::size_t nRowsB,
							const std::size_t nColsB, const std::size_t nColsC, const MatrixOperation opB, const MatrixOperation opC, const typename DomainTraits<DomainT>::Type alpha,
							const typename DomainTraits<DomainT>::Type beta)
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(B.pointer != 0);
		assert(C.pointer != 0);
		assert(nRowsB <= B.nRows);
		assert(nColsB <= B.nCols);
		assert(nColsC <= C.nCols);

		INVOKE_PROVIDER_FUNCTION(SubMultiply, A, B, C, nRowsB, nColsB, nColsC, opB, opC, alpha, beta);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void BatchedMultiply(buffer::MemoryCube<ProviderT, DomainT>& A, const buffer::MemoryCube<ProviderT, DomainT>& B, const buffer::MemoryCube<ProviderT, DomainT>& C, const std::size_t strideB,
								const std::size_t strideC, const MatrixOperation opB, const MatrixOperation opC, const typename DomainTraits<DomainT>::Type alpha,
								const typename DomainTraits<DomainT>::Type beta)
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(B.pointer != 0);
		assert(C.pointer != 0);

		INVOKE_PROVIDER_FUNCTION(BatchedMultiply, A, B, C, strideB, strideC, opB, opC, alpha, beta);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void Dot(buffer::MemoryBuffer<ProviderT, DomainT>& y, const buffer::MemoryTile<ProviderT, DomainT>& A, const buffer::MemoryBuffer<ProviderT, DomainT>& x, const MatrixOperation opA,
					const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta)
	{
		static_assert(OnHost<ProviderT>());

		assert(y.pointer != 0);
		assert(A.pointer != 0);
		assert(x.pointer != 0);
		assert(y.size == A.nRows);
		assert(A.nCols == x.size);

		INVOKE_PROVIDER_FUNCTION(Dot, y, A, x, opA, alpha, beta);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void KroneckerProduct(buffer::MemoryTile<ProviderT, DomainT>& A, const buffer::MemoryBuffer<ProviderT, DomainT>& x, const buffer::MemoryBuffer<ProviderT, DomainT>& y,
								 const typename DomainTraits<DomainT>::Type alpha)
	{
		static_assert(OnHost<ProviderT>());

		assert(y.pointer != 0);
		assert(A.pointer != 0);
		assert(x.pointer != 0);
		assert(A.nRows == x.size);
		assert(A.nCols == y.size);

		INVOKE_PROVIDER_FUNCTION(KroneckerProduct, A, x, y, alpha);
	}

	template<Provider ProviderT, MathDomain DomainT, LinearSystemSolverType SolverT>
	inline bool Solve(const buffer::MemoryTile<ProviderT, DomainT>& A, buffer::MemoryTile<ProviderT, DomainT>& B, const MatrixOperation opA)
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(B.pointer != 0);
		assert(A.nRows == B.nRows);

		INVOKE_PROVIDER_FUNCTION(Solve, A, B, opA);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void ArgAbsMin(int& argMin, const buffer::MemoryBuffer<ProviderT, DomainT>& x)
	{
		static_assert(OnHost<ProviderT>());

		assert(x.pointer != 0);

		INVOKE_PROVIDER_FUNCTION(ArgAbsMin, argMin, x);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void ColumnWiseArgAbsMin(buffer::MemoryBuffer<ProviderT, DomainT>& argMin, const buffer::MemoryTile<ProviderT, DomainT>& A)
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(A.nRows == argMin.size);

		INVOKE_PROVIDER_FUNCTION(ColumnWiseArgAbsMin, argMin, A);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void ArgAbsMax(int& argMax, const buffer::MemoryBuffer<ProviderT, DomainT>& x)
	{
		static_assert(OnHost<ProviderT>());

		assert(x.pointer != 0);

		INVOKE_PROVIDER_FUNCTION(ArgAbsMax, argMax, x);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void ColumnWiseArgAbsMax(buffer::MemoryBuffer<ProviderT, DomainT>& argMax, const buffer::MemoryTile<ProviderT, DomainT>& A)
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(A.nRows == argMax.size);

		INVOKE_PROVIDER_FUNCTION(ColumnWiseArgAbsMax, argMax, A);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void EuclideanNorm(typename DomainTraits<DomainT>::Type& norm, const buffer::MemoryBuffer<ProviderT, DomainT>& z)
	{
		static_assert(OnHost<ProviderT>());

		assert(z.pointer != 0);

		INVOKE_PROVIDER_FUNCTION(EuclideanNorm, norm, z);
	}

	// Sparse
	template<Provider ProviderT, MathDomain DomainT>
	inline void SparseAdd(buffer::MemoryBuffer<ProviderT, DomainT>& z, const buffer::SparseMemoryBuffer<ProviderT, DomainT>& x, const buffer::MemoryBuffer<ProviderT, DomainT>& y,
						  const typename DomainTraits<DomainT>::Type alpha)
	{
		static_assert(OnHost<ProviderT>());

		assert(z.pointer != 0);
		assert(x.pointer != 0);
		assert(y.pointer != 0);
		assert(z.size == y.size);

		if constexpr (ProviderT == Provider::Mkl)
			la::routines::mkl::SparseAdd(z, x, y, alpha);
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void SparseDot(buffer::MemoryBuffer<ProviderT, DomainT>& y, const buffer::SparseMemoryTile<ProviderT, DomainT>& A, const buffer::MemoryBuffer<ProviderT, DomainT>& x,
						  const MatrixOperation opA, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta)
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(x.pointer != 0);
		assert(y.pointer != 0);
		assert(A.nRows == y.size);
		assert(A.nCols == x.size);

		if constexpr (ProviderT == Provider::Mkl)
			la::routines::mkl::SparseDot(y, A, x, opA, alpha, beta);
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void SparseMultiply(buffer::MemoryTile<ProviderT, DomainT>& A, const buffer::SparseMemoryTile<ProviderT, DomainT>& B, const buffer::MemoryTile<ProviderT, DomainT>& C,
							   const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha)
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(B.pointer != 0);
		assert(C.pointer != 0);
		assert(A.nRows == B.nRows);
		assert(A.nCols == C.nCols);
		assert(B.nCols == C.nRows);

		if constexpr (ProviderT == Provider::Mkl)
			la::routines::mkl::SparseMultiply(A, B, C, opB, alpha);
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT, LinearSystemSolverType SolverT>
	inline bool SparseSolve(buffer::SparseMemoryTile<ProviderT, DomainT>& A, buffer::MemoryTile<ProviderT, DomainT>& B)
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(B.pointer != 0);
		assert(A.nRows == B.nRows);

		if constexpr (ProviderT == Provider::Mkl)
			return la::routines::mkl::SparseSolve(A, B);
		else
			StaticAssertFail<ProviderT>();
	}

#undef INVOKE_PROVIDER_FUNCTION
}	 // namespace la::routines::host
