
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"
#include "Buffers/MemoryCube.h"

#include "Routines/Vendors/MklWrappers.h"
#include "Routines/Vendors/OpenBlasWrappers.h"
#include "Routines/Vendors/AtlasWrappers.h"
#include "Routines/Vendors/BlasLapackWrappers.h"
#include "Routines/Initializers.h"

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

	// z = alpha * x + y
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

	// z += alpha * x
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

	// A = alpha * A + beta * B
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

	// z *= alpha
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

	// z[i, j] *= alpha[j]
	template<Provider ProviderT, MathDomain DomainT>
	inline void ScaleColumns(buffer::MemoryTile<ProviderT, DomainT>& z, const buffer::MemoryBuffer<ProviderT, DomainT>& alpha)
	{
		static_assert(OnHost<ProviderT>());

		assert(z.pointer != 0);
		assert(alpha.pointer != 0);
		assert(z.nCols == alpha.size);

		INVOKE_PROVIDER_FUNCTION(ScaleColumns, z, alpha);
	}

	// z = alpha * x * y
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

	// A = alpha * B * C + beta * A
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

	// A[i] = alpha * B[i] * C[i] + beta * A[i]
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

	// y = alpha * A * x + beta * y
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

	 // A += alpha * x * y^T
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

	/**
		 *	T[i] += alpha * A[i] * B[i]^T,
		 *	NB: Instead of writing in A's depth, we're writing in A columns, so that effectively A is a collection of matrices.
		 *	    This helps when using NN gradient descent
	 */
	template<Provider ProviderT, MathDomain DomainT>
	inline void BatchedTransposedKroneckerProduct(buffer::MemoryCube<ProviderT, DomainT>& T, const buffer::MemoryTile<ProviderT, DomainT>& x, const buffer::MemoryTile<ProviderT, DomainT>& y, const typename DomainTraits<DomainT>::Type alpha)
	{
		static_assert(OnHost<ProviderT>());

		assert(T.pointer != 0);
		assert(x.pointer != 0);
		assert(y.pointer != 0);

		// TODO: no native function that does that
		buffer::MemoryTile<ProviderT, DomainT> t {};
		buffer::MemoryBuffer<ProviderT, DomainT> _x {};
		buffer::MemoryBuffer<ProviderT, DomainT> _y {};

		for (std::size_t n = 0; n < T.nCubes; ++n)
		{
			ExtractMatrixBufferFromCube(t, T, n);
			ExtractColumnBufferFromMatrix(_x, x, n);
			ExtractColumnBufferFromMatrix(_y, y, n);
			KroneckerProduct(t, _x, _y, alpha);
		}
	}

	 // A = cumsum(A)
	template<Provider ProviderT, MathDomain DomainT>
	inline void CumulativeRowSum(buffer::MemoryTile<ProviderT, DomainT>& A)
	{
		static_assert(OnHost<ProviderT>());
		assert(A.pointer != 0);

		buffer::MemoryTile<ProviderT, DomainT> ones(0x0, A.nRows, A.nCols);
		Alloc(ones);
		OnesUpperTriangular(ones);

		buffer::MemoryTile<ProviderT, DomainT> buffer(0x0, A.nRows, A.nCols);
		Alloc(buffer);

		Copy(buffer, A);
		Multiply(A, ones, buffer);

		Free(ones);
		Free(buffer);

	}

	 // x = sum(A[:, ])
	template<Provider ProviderT, MathDomain DomainT>
	inline void RowWiseSum(buffer::MemoryBuffer<ProviderT, DomainT>& x, const buffer::MemoryTile<ProviderT, DomainT>& A, buffer::MemoryBuffer<ProviderT, DomainT>& cache, const MatrixOperation aOperation = MatrixOperation::None)
	{
		static_assert(OnHost<ProviderT>());

		auto dim = aOperation == MatrixOperation::None ? A.nCols : A.nRows;
		if (cache.size != dim)
		{
			if (cache.pointer != 0)
				Free(cache);
			cache.pointer = 0;
		}

		if (cache.pointer == 0)
		{
			cache = buffer::MemoryBuffer<ProviderT, DomainT>{ cache.pointer, dim };
			Alloc(cache);
			Initialize(cache, 1.0);
		}

		Dot(x, A, cache, aOperation);
	}

	// x = sum(A[:, :, ])
	template<Provider ProviderT, MathDomain DomainT>
	extern void CubeWiseSum(buffer::MemoryTile<ProviderT, DomainT>& A, const buffer::MemoryCube<ProviderT, DomainT>& T, buffer::MemoryCube<ProviderT, DomainT>& cacheReshape, buffer::MemoryBuffer<ProviderT, DomainT>& cacheOnes)
	{
		if (cacheOnes.size != T.nCubes)
		{
			if (cacheOnes.pointer != 0)
				Free(cacheOnes);
			cacheOnes.pointer = 0;
		}

		if (cacheOnes.pointer == 0)
		{
			cacheOnes = MemoryBuffer(0, T.nCubes, T.memorySpace, T.mathDomain);
			Alloc(cacheOnes);
			Initialize(cacheOnes, 1.0);
		}

		// reshape T into nCols blocks of [nRows * nCubes]
		if (cacheReshape.nRows != T.nRows || cacheReshape.nCols != T.nCubes || cacheReshape.nCubes != T.nCols)
		{
			if (cacheReshape.pointer != 0)
				Free(cacheReshape);
			cacheReshape.pointer = 0;
		}

		if (cacheReshape.pointer == 0)
		{
			cacheReshape = MemoryCube(0, T.nRows, T.nCubes, T.nCols, T.memorySpace, T.mathDomain);
			Alloc(cacheReshape);
		}

		auto reshapeWorker = [](auto* out, const auto* in, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes) {
			const auto inMatrixSize = nRows * nCols;
			const auto outMatrixSize = nRows * nCubes;
			for (std::size_t i = 0; i < nRows; ++i)
			{
				for (std::size_t j = 0; j < nCols; ++j)
				{
					const auto inStride = i + j * nRows;
					const auto outOffset = i + j * outMatrixSize;
					for (std::size_t k = 0; k < nCubes; ++k)
						out[outOffset + k * nRows] = in[inStride + k * inMatrixSize];
				}
			}
		};

		reshapeWorker(cacheReshape.GetPointer(), T.GetPointer(), T.nRows, T.nCols, T.nCubes);

		buffer::MemoryCube<ProviderT, DomainT> tmp1(A.pointer, A.nRows, 1, T.nCubes, A.memorySpace, A.mathDomain);
		buffer::MemoryCube<ProviderT, DomainT> tmp2(cacheReshape.pointer, cacheReshape.nRows, cacheReshape.nCols, 0, A.memorySpace, A.mathDomain);
		buffer::MemoryCube<ProviderT, DomainT> tmp3(cacheOnes.pointer, cacheOnes.size, 0, 0, A.memorySpace, A.mathDomain);
		BatchedMultiply(tmp1, tmp2, tmp3, cacheReshape.nRows * cacheReshape.nCols, 0);
	}

	 // A = A^(-1) by means of LU factorization (NB: don't use this directly, favour a Solver instead)
	template<Provider ProviderT, MathDomain DomainT>
	void Invert(buffer::MemoryTile<ProviderT, DomainT>& A, const MatrixOperation aOperation = MatrixOperation::None)
	{
		buffer::MemoryTile<ProviderT, DomainT> eye(0x0, A.nRows, A.nRows);
		Alloc(eye);
		Eye(eye);

		// A^{-1} -> eye
		Solve(A, eye, aOperation);

		// eye -> A
		Copy(A, eye);

		Free(eye);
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
