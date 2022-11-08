
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryCube.h"
#include "Buffers/MemoryTile.h"
#include "Buffers/TridiagonalMemoryBuffer.h"

#include "Routines/Vendors/AtlasWrappers.h"
#include "Routines/Vendors/BlasLapackWrappers.h"
#include "Routines/Vendors/MklWrappers.h"
#include "Routines/Vendors/OpenBlasWrappers.h"

#include "Routines/Initializers.h"
#include "Routines/MemoryManager.h"

#include "Impl/Assert.h"

#include <algorithm>

namespace la::routines::host
{
#define INVOKE_PROVIDER_FUNCTION(FUNCTION, ...)                                                                                                                                                        \
	if constexpr (ProviderT == Provider::Mkl)                                                                                                                                                          \
		return la::routines::mkl::FUNCTION(__VA_ARGS__);                                                                                                                                               \
	else if constexpr (ProviderT == Provider::BlasLapack)                                                                                                                                              \
		return la::routines::blas_lapack::FUNCTION(__VA_ARGS__);                                                                                                                                       \
	else if constexpr (ProviderT == Provider::OpenBlas)                                                                                                                                                \
		return la::routines::open_blas::FUNCTION(__VA_ARGS__);                                                                                                                                         \
	else if constexpr (ProviderT == Provider::Atlas)                                                                                                                                                   \
		return la::routines::atlas::FUNCTION(__VA_ARGS__);                                                                                                                                             \
	else                                                                                                                                                                                               \
		StaticAssertFail<ProviderT>()

	// Dense

	// z = alpha * x + y
	template<Provider ProviderT, MathDomain DomainT>
	inline void Add(buffer::MemoryBuffer<ProviderT, DomainT>& z, const buffer::MemoryBuffer<ProviderT, DomainT>& x, const buffer::MemoryBuffer<ProviderT, DomainT>& y,
					const typename DomainTraits<DomainT>::Type alpha) noexcept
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
	inline void AddEqual(buffer::MemoryBuffer<ProviderT, DomainT>& z, const buffer::MemoryBuffer<ProviderT, DomainT>& x, const typename DomainTraits<DomainT>::Type alpha) noexcept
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
							   const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(B.pointer != 0);

#ifndef NDEBUG
		std::size_t rowsA = opA == MatrixOperation::None ? A.nRows : A.nCols;
		std::size_t colsA = opA == MatrixOperation::None ? A.nCols : A.nRows;

		std::size_t rowsB = opB == MatrixOperation::None ? B.nRows : B.nCols;
		std::size_t colsB = opB == MatrixOperation::None ? B.nCols : B.nRows;
		assert(rowsA == rowsB);
		assert(colsA == colsB);
#endif

		INVOKE_PROVIDER_FUNCTION(AddEqualMatrix, A, B, opA, opB, alpha, beta);
	}

	// z *= alpha
	template<Provider ProviderT, MathDomain DomainT>
	inline void Scale(buffer::MemoryBuffer<ProviderT, DomainT>& z, const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		static_assert(OnHost<ProviderT>());

		if constexpr (DomainT == MathDomain::Int)
		{
			auto* zPointer = z.GetPointer();

			std::transform(zPointer, zPointer + z.size, zPointer, [alpha](const auto x) { return x * alpha; });
			return;
		}
		else
		{
			INVOKE_PROVIDER_FUNCTION(Scale, z, alpha);
		}
	}

	// z[i, j] *= alpha[j]
	template<Provider ProviderT, MathDomain DomainT>
	inline void ScaleColumns(buffer::MemoryTile<ProviderT, DomainT>& z, const buffer::MemoryBuffer<ProviderT, DomainT>& alpha) noexcept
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
								   const typename DomainTraits<DomainT>::Type alpha) noexcept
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
							const typename DomainTraits<DomainT>::Type beta) noexcept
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
								const typename DomainTraits<DomainT>::Type beta) noexcept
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
					const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(y.pointer != 0);
		assert(A.pointer != 0);
		assert(x.pointer != 0);

#ifndef NDEBUG
		std::size_t rowsA = opA == MatrixOperation::None ? A.nRows : A.nCols;
		std::size_t colsA = opA == MatrixOperation::None ? A.nCols : A.nRows;
		assert(rowsA == y.size);
		assert(colsA == x.size);
#endif

		INVOKE_PROVIDER_FUNCTION(Dot, y, A, x, opA, alpha, beta);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void BatchedDot(buffer::MemoryTile<ProviderT, DomainT>& A, const buffer::MemoryCube<ProviderT, DomainT>& B, const buffer::MemoryTile<ProviderT, DomainT>& C, const std::size_t strideB,
								const std::size_t strideC, const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha,
								const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(B.pointer != 0);
		assert(C.pointer != 0);

		if constexpr (ProviderT == Provider::Mkl)
		{
			la::routines::mkl::BatchedDot(A, B, C, strideB, strideC, opB, alpha, beta);
		}
		else
		{
			for (std::size_t k = 0; k < B.nCubes; ++k)
			{
				auto a = buffer::ExtractColumnBufferFromMatrix(A, k);
				auto b = buffer::ExtractMatrixBufferFromCube(B, k);
				auto c = buffer::ExtractColumnBufferFromMatrix(C, k);
				Dot(a, b, c, opB, alpha, beta);
			}
		}
	}

	// A += alpha * x * y^T
	template<Provider ProviderT, MathDomain DomainT>
	inline void KroneckerProduct(buffer::MemoryTile<ProviderT, DomainT>& A, const buffer::MemoryBuffer<ProviderT, DomainT>& x, const buffer::MemoryBuffer<ProviderT, DomainT>& y,
								 const typename DomainTraits<DomainT>::Type alpha) noexcept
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
	inline void BatchedTransposedKroneckerProduct(buffer::MemoryCube<ProviderT, DomainT>& T, const buffer::MemoryTile<ProviderT, DomainT>& x, const buffer::MemoryTile<ProviderT, DomainT>& y,
												  const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(T.pointer != 0);
		assert(x.pointer != 0);
		assert(y.pointer != 0);

		// TODO: no native function that does that
		for (std::size_t n = 0; n < T.nCubes; ++n)
		{
			auto t = ExtractMatrixBufferFromCube(T, n);
			KroneckerProduct(t, ExtractColumnBufferFromMatrix(x, n), ExtractColumnBufferFromMatrix(y, n), alpha);
		}
	}

	// A = cumsum(A)
	template<Provider ProviderT, MathDomain DomainT>
	inline void CumulativeRowSum(buffer::MemoryTile<ProviderT, DomainT>& A) noexcept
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
	inline void RowWiseSum(buffer::MemoryBuffer<ProviderT, DomainT>& x, const buffer::MemoryTile<ProviderT, DomainT>& A, buffer::MemoryBuffer<ProviderT, DomainT>& cache,
						   const MatrixOperation aOperation = MatrixOperation::None) noexcept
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
			cache = buffer::MemoryBuffer<ProviderT, DomainT> { cache.pointer, dim };
			Alloc(cache);
			Fill(cache, 1.0);
		}

		Dot(x, A, cache, aOperation, typename DomainTraits<DomainT>::Type(1), typename DomainTraits<DomainT>::Type(0));
	}

	// x = sum(A[:, :, ])
	template<Provider ProviderT, MathDomain DomainT>
	extern void CubeWiseSum(buffer::MemoryTile<ProviderT, DomainT>& A, const buffer::MemoryCube<ProviderT, DomainT>& T, buffer::MemoryCube<ProviderT, DomainT>& cacheReshape,
							buffer::MemoryBuffer<ProviderT, DomainT>& cacheOnes) noexcept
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

		auto reshapeWorker = [](auto* out, const auto* in, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes)
		{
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

	template<Provider ProviderT, MathDomain DomainT>
	inline void ArgAbsMin(int& argMin, const buffer::MemoryBuffer<ProviderT, DomainT>& x) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(x.pointer != 0);

		INVOKE_PROVIDER_FUNCTION(ArgAbsMin, argMin, x);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void ColumnWiseArgAbsMin(buffer::MemoryBuffer<ProviderT, MathDomain::Int>& argMin, const buffer::MemoryTile<ProviderT, DomainT>& A) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(A.nCols == argMin.size);

		INVOKE_PROVIDER_FUNCTION(ColumnWiseArgAbsMin, argMin, A);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void ArgAbsMax(int& argMax, const buffer::MemoryBuffer<ProviderT, DomainT>& x) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(x.pointer != 0);

		INVOKE_PROVIDER_FUNCTION(ArgAbsMax, argMax, x);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void ColumnWiseArgAbsMax(buffer::MemoryBuffer<ProviderT, MathDomain::Int>& argMax, const buffer::MemoryTile<ProviderT, DomainT>& A) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(A.nCols == argMax.size);

		INVOKE_PROVIDER_FUNCTION(ColumnWiseArgAbsMax, argMax, A);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void EuclideanNorm(typename DomainTraits<DomainT>::Type& norm, const buffer::MemoryBuffer<ProviderT, DomainT>& z) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(z.pointer != 0);

		INVOKE_PROVIDER_FUNCTION(EuclideanNorm, norm, z);
	}

	// Dense Solvers
	template<Provider ProviderT, MathDomain DomainT>
	inline bool LuFactorization(buffer::MemoryTile<ProviderT, DomainT>& A, buffer::MemoryBuffer<ProviderT, MathDomain::Int>& pivot) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(pivot.pointer != 0);
		assert(pivot.size == A.nRows);

		INVOKE_PROVIDER_FUNCTION(LuFactorization, A, pivot);
	}
	template<Provider ProviderT, MathDomain DomainT>
	inline bool LuSolve(const buffer::MemoryTile<ProviderT, DomainT>& luFactorization, buffer::MemoryTile<ProviderT, DomainT>& rhs, const buffer::MemoryBuffer<ProviderT, MathDomain::Int>& pivot,
						const MatrixOperation opA) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(luFactorization.pointer != 0);
		assert(luFactorization.nRows == rhs.nRows);
		assert(pivot.size == rhs.nRows);

		INVOKE_PROVIDER_FUNCTION(LuSolve, luFactorization, rhs, pivot, opA);
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline bool QrFactorization(buffer::MemoryTile<ProviderT, DomainT>& A, buffer::MemoryBuffer<ProviderT, DomainT>& tau, buffer::MemoryBuffer<ProviderT, DomainT>& workBuffer) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(tau.pointer != 0);
		assert(tau.size == A.nRows);

		INVOKE_PROVIDER_FUNCTION(QrFactorization, A, tau, workBuffer);
	}
	template<Provider ProviderT, MathDomain DomainT>
	inline bool QrSolve(const buffer::MemoryTile<ProviderT, DomainT>& qrFactorization, buffer::MemoryTile<ProviderT, DomainT>& rhs, const buffer::MemoryBuffer<ProviderT, DomainT>& tau,
						buffer::MemoryBuffer<ProviderT, DomainT>& workBuffer, const MatrixOperation opA) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(qrFactorization.pointer != 0);
		assert(qrFactorization.nRows == rhs.nRows);
		assert(tau.size == rhs.nRows);

		INVOKE_PROVIDER_FUNCTION(QrSolve, qrFactorization, rhs, tau, workBuffer, opA);
	}

	// Sparse

	// z += alpha * x
	template<Provider ProviderT, MathDomain DomainT>
	inline void SparseAddEqual(buffer::MemoryBuffer<ProviderT, DomainT>& z, const buffer::SparseMemoryBuffer<ProviderT, DomainT>& x, const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(z.pointer != 0);
		assert(x.pointer != 0);

		if constexpr (DomainT == MathDomain::Int)
		{
			auto* zPointer = z.GetPointer();
			const auto* xPointer = x.GetPointer();
			const auto* indices = x.GetIndexPointer();

			for (std::size_t i = 0; i < x.size; ++i)
				zPointer[indices[i]] += xPointer[i] * alpha;
			return;
		}
		else
		{
			INVOKE_PROVIDER_FUNCTION(SparseAddEqual, z, x, alpha);
		}
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void AllocateCsrHandle(buffer::SparseMemoryTile<ProviderT, DomainT>& A) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0x0);
		assert(A.thirdPartyHandle == 0x0);

		if constexpr (ProviderT == Provider::Mkl)
		{
			la::routines::mkl::AllocateCsrHandle(A);
		}
		else
			StaticAssertFail<ProviderT>();
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void FreeCsrHandle(buffer::SparseMemoryTile<ProviderT, DomainT>& A) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0x0);
		assert(A.thirdPartyHandle != 0x0);

		if constexpr (ProviderT == Provider::Mkl)
		{
			la::routines::mkl::FreeCsrHandle(A);
		}
		else
			StaticAssertFail<ProviderT>();

		A.thirdPartyHandle = 0x0;
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void SparseDot(buffer::MemoryBuffer<ProviderT, DomainT>& y, const buffer::SparseMemoryTile<ProviderT, DomainT>& A, const buffer::MemoryBuffer<ProviderT, DomainT>& x,
						  const MatrixOperation opA, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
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
	inline void BatchedSparseDot(buffer::MemoryTile<ProviderT, DomainT>& y, const buffer::SparseMemoryCube<ProviderT, DomainT>& A, const buffer::MemoryTile<ProviderT, DomainT>& x,
								 const std::size_t strideRows, const std::size_t strideValues, const std::size_t strideX, const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha,
								 const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		static_assert(OnHost<ProviderT>());

		// no host provider supports this, revert to a simple for loop
		for (std::size_t k = 0; k < A.nCubes; ++k)
		{
			auto _y = buffer::ExtractColumnBufferFromMatrix(y, k);
			const auto _x = buffer::ExtractColumnBufferFromMatrix(x, strideX > 0 ? k : 0);
			auto _a = buffer::ExtractSparseMatrixBufferFromCube(A, strideRows * strideValues > 0 ? k : 0);
			AllocateCsrHandle(_a);
			SparseDot(_y, _a, _x, opB, alpha, beta);
			FreeCsrHandle(_a);
		}
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void SparseMultiply(buffer::MemoryTile<ProviderT, DomainT>& A, const buffer::SparseMemoryTile<ProviderT, DomainT>& B, const buffer::MemoryTile<ProviderT, DomainT>& C,
							   const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(B.pointer != 0);
		assert(C.pointer != 0);
		assert(A.nRows == B.nRows);
		assert(A.nCols == C.nCols);
		assert(B.nCols == C.nRows);

		if constexpr (ProviderT == Provider::Mkl)
			la::routines::mkl::SparseMultiply(A, B, C, opB, alpha, beta);
		else
			StaticAssertFail<ProviderT>();
	}
	template<Provider ProviderT, MathDomain DomainT>
	inline void BatchedSparseMultiply(buffer::MemoryCube<ProviderT, DomainT>& A, const buffer::SparseMemoryCube<ProviderT, DomainT>& B, const buffer::MemoryCube<ProviderT, DomainT>& C,
									  const std::size_t /*strideRows*/, const std::size_t strideValues, const std::size_t strideC,const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha,
									  const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		static_assert(OnHost<ProviderT>());

		// no host provider supports this, revert to a simple for loop
		for (std::size_t k = 0; k < A.nCubes; ++k)
		{
			auto _a = buffer::ExtractMatrixBufferFromCube(A, k);
			auto _c = buffer::ExtractMatrixBufferFromCube(C, strideC > 0 ? k : 0);
			auto _b = buffer::ExtractSparseMatrixBufferFromCube(B, strideValues > 0 ? k : 0);
			AllocateCsrHandle(_b);
			SparseMultiply(_a, _b, _c, opB, alpha, beta);
			FreeCsrHandle(_b);
		}
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void SparseLuSolve(buffer::SparseMemoryTile<ProviderT, DomainT>& A, const buffer::SparseMemoryTile<ProviderT, DomainT>& B, const buffer::MemoryTile<ProviderT, DomainT>& C,
							  const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(A.pointer != 0);
		assert(B.pointer != 0);
		assert(C.pointer != 0);
		assert(A.nRows == B.nRows);
		assert(A.nCols == C.nCols);
		assert(B.nCols == C.nRows);

		if constexpr (ProviderT == Provider::Mkl)
			la::routines::mkl::SparseMultiply(A, B, C, opB, alpha, beta);
		else
			StaticAssertFail<ProviderT>();
	}

	// Tridiagonal BLAS
	// y = alpha * T * x + beta * y
	template<Provider ProviderT, MathDomain DomainT>
	inline void Dot(buffer::MemoryBuffer<ProviderT, DomainT>& y, const buffer::TridiagonalMemoryBuffer<ProviderT, DomainT>& T, const buffer::MemoryBuffer<ProviderT, DomainT>& x,
					const MatrixOperation opA, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		static_assert(OnHost<ProviderT>());

		assert(y.pointer != 0);
		assert(T.lowerDiagonal.pointer != 0);
		assert(T.diagonal.pointer != 0);
		assert(T.upperDiagonal.pointer != 0);
		assert(x.pointer != 0);
		assert(T.diagonal.size == y.size);
		assert(T.diagonal.size == x.size);

		const auto* lowerDiag_ = opA == MatrixOperation::None ? T.lowerDiagonal.GetPointer() : (T.upperDiagonal.GetPointer() - 1);
		const auto* upperDiag_ = opA == MatrixOperation::None ? T.upperDiagonal.GetPointer() : (T.lowerDiagonal.GetPointer() + 1);

		// no native routine, so I'm writing my naive implementation
		y.GetPointer()[0] = alpha * (T.diagonal.GetPointer()[0] * x.GetPointer()[0] + upperDiag_[0] * x.GetPointer()[1]) + beta * y.GetPointer()[0];
		for (std::size_t i = 1; i < T.diagonal.size - 1; ++i)
		{
			y.GetPointer()[i] = alpha * (lowerDiag_[i] * x.GetPointer()[i - 1] + T.diagonal.GetPointer()[i] * x.GetPointer()[i] + upperDiag_[i] * x.GetPointer()[i + 1]) + beta * y.GetPointer()[i];
		}
		y.GetPointer()[x.size - 1] =
			alpha * (lowerDiag_[x.size - 1] * x.GetPointer()[x.size - 2] + T.diagonal.GetPointer()[x.size - 1] * x.GetPointer()[x.size - 1]) + beta * y.GetPointer()[x.size - 1];
	}

	// A = alpha * B * C + beta * A
	template<Provider ProviderT, MathDomain DomainT>
	inline void Multiply(buffer::MemoryTile<ProviderT, DomainT>& A, const buffer::TridiagonalMemoryBuffer<ProviderT, DomainT>& B, const buffer::MemoryTile<ProviderT, DomainT>& C,
						 const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		static_assert(OnHost<ProviderT>());

		// no native routine, so I'm writing my naive implementation
		for (std::size_t j = 0; j < B.diagonal.size; ++j)
		{
			auto aColumn = buffer::ExtractColumnBufferFromMatrix(A, j);
			auto cColumn = buffer::ExtractColumnBufferFromMatrix(C, j);
			Dot(aColumn, B, cColumn, opB, alpha, beta);
		}
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void ThomasAlgorithm(buffer::MemoryTile<ProviderT, DomainT>& out, const buffer::TridiagonalMemoryBuffer<ProviderT, DomainT>& A, const buffer::MemoryTile<ProviderT, DomainT>& rhs,
								buffer::MemoryBuffer<ProviderT, DomainT>& workBuffer, const MatrixOperation opB) noexcept
	{
		static_assert(OnHost<ProviderT>());

		static constexpr auto one = typename DomainTraits<DomainT>::Type(1);

		const auto* lowerDiag_ = opB == MatrixOperation::None ? A.lowerDiagonal.GetPointer() : (A.upperDiagonal.GetPointer() - 1);
		const auto* upperDiag_ = opB == MatrixOperation::None ? A.upperDiagonal.GetPointer() : (A.lowerDiagonal.GetPointer() + 1);
		const auto* diag_ = A.diagonal.GetPointer();

		const auto diagInverse = one / diag_[0];
		workBuffer.GetPointer()[0] = upperDiag_[0] * diagInverse;

		for (std::size_t j = 0; j < out.nCols; ++j)
		{
			out.GetPointer()[0 + j * out.nCols] = rhs.GetPointer()[0 + j * out.nCols] / diagInverse;

			// forward substitution
			for (std::size_t i = 1; i < out.nRows; ++i)
			{
				const auto m = one / (diag_[i] - lowerDiag_[i] * workBuffer.GetPointer()[static_cast<int>(i) - 1]);
				workBuffer.GetPointer()[i] = upperDiag_[i] * m;
				out.GetPointer()[i + j * out.nCols] = (rhs.GetPointer()[i + j * out.nCols] - lowerDiag_[i] * out.GetPointer()[i - 1 + j * out.nCols]) * m;
			}

			// backward substitution
			for (std::size_t iIter = out.nRows - 1; iIter != 0; --iIter)
			{
				const auto i = iIter - 1;
				out.GetPointer()[i + j * out.nCols] -= workBuffer.GetPointer()[i] * out.GetPointer()[iIter + j * out.nCols];
			}
		}
	}

	template<Provider ProviderT, MathDomain DomainT>
	inline void Transpose(buffer::MemoryTile<ProviderT, DomainT>& out, const buffer::MemoryTile<ProviderT, DomainT>& in) noexcept
	{
		static_assert(OnHost<ProviderT>());
		// in-place transposition is a very hard task, even MKL with imatcopy has very poor performance
		assert(out.pointer != in.pointer);

		if constexpr (ProviderT == la::Provider::Mkl)
			return routines::mkl::Transpose(out, in);

		// naive transpose
		for (std::size_t i = 0; i < in.nRows; ++i)
			for (std::size_t j = 0; j < in.nCols; ++j)
				out.GetPointer()[j + i * in.nCols] = in.GetPointer()[i + j * in.nRows];
	}

#undef INVOKE_PROVIDER_FUNCTION
}	 // namespace la::routines::host
