
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryCube.h"
#include "Buffers/MemoryTile.h"

#include "Buffers/SparseMemoryBuffer.h"
#include "Buffers/SparseMemoryTile.h"


#include "Enums/LinearSystemSolverType.h"
#include "Enums/MatrixOperation.h"

#ifdef LA_USE_LAPACK_BLAS

	#include "Routines/MemoryManager.h"

	#include "Assert.h"

	#include <cblas.h>

	#include <array>
	#include <vector>

namespace la::routines::blas_lapack
{
	static constexpr auto ProviderT = Provider::BlasLapack;
	
	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using MemoryTile = buffer::MemoryTile<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using MemoryCube = buffer::MemoryCube<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using SparseMemoryBuffer = buffer::SparseMemoryBuffer<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using SparseMemoryTile = buffer::SparseMemoryTile<ProviderT, DomainT>;

	static constexpr CBLAS_LAYOUT columnMajorLayout = CBLAS_LAYOUT::CblasColMajor;
	static constexpr std::array<CBLAS_TRANSPOSE, 2> mklOperationsEnum = { CBLAS_TRANSPOSE::CblasNoTrans, CBLAS_TRANSPOSE::CblasTrans };
	static constexpr char columnMajorOrdering = 'C';

	template<MathDomain DomainT>
	inline void Copy(MemoryBuffer<DomainT>& dest, const MemoryBuffer<DomainT>& source)
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_scopy(static_cast<int>(dest.size), buffer::GetPointer(source), 1, buffer::GetPointer(dest), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dcopy(static_cast<int>(dest.size), buffer::GetPointer(source), 1, buffer::GetPointer(dest), 1);
		else
			StaticAssertFail<DomainT>();
	}

	// Blas
	template<MathDomain DomainT>
	inline void Add(MemoryBuffer<DomainT>& z, const MemoryBuffer<DomainT>& x, const MemoryBuffer<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha)
	{
		Copy<DomainT>(z, y);

		if constexpr (DomainT == MathDomain::Float)
			cblas_saxpy(static_cast<int>(z.size), alpha, buffer::GetPointer(x), 1, buffer::GetPointer(z), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cblas_daxpy(static_cast<int>(z.size), alpha, buffer::GetPointer(x), 1, buffer::GetPointer(z), 1);
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void AddEqual(MemoryBuffer<DomainT>& z, const MemoryBuffer<DomainT>& x, const typename DomainTraits<DomainT>::Type alpha)
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_saxpy(static_cast<int>(z.size), alpha, buffer::GetPointer(x), 1, buffer::GetPointer(z), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cblas_daxpy(static_cast<int>(z.size), alpha, buffer::GetPointer(x), 1, buffer::GetPointer(z), 1);
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void Scale(MemoryBuffer<DomainT>& z, const typename DomainTraits<DomainT>::Type alpha)
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_sscal(static_cast<int>(z.size), alpha, z.GetPointer(), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dscal(static_cast<int>(z.size), alpha, z.GetPointer(), 1);
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void ScaleColumns(MemoryTile<DomainT>& z, const MemoryBuffer<DomainT>& alpha)
	{
		for (size_t i = 0; i < z.nCols; ++i)
		{
			if constexpr (DomainT == MathDomain::Float)
				cblas_sscal(static_cast<int>(z.nRows), alpha.GetPointer()[i], z.GetPointer()[i * z.nRows], 1);
			else if constexpr (DomainT == MathDomain::Double)
				cblas_dscal(static_cast<int>(z.nRows), alpha.GetPointer()[i], z.GetPointer()[i * z.nRows], 1);
			else
				StaticAssertFail<DomainT>();
		}
	}

	template<MathDomain DomainT>
	inline void SubMultiply(MemoryTile<DomainT>& A, const MemoryTile<DomainT>& B, const MemoryTile<DomainT>& C, const std::size_t nRowsB, const std::size_t nColsB, const std::size_t nColsC,
							const MatrixOperation opB, const MatrixOperation opC, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta)
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_sgemm(columnMajorLayout, mklOperationsEnum[static_cast<unsigned>(opB)], mklOperationsEnum[static_cast<unsigned>(opC)], static_cast<int>(nRowsB), static_cast<int>(nColsC),
						static_cast<int>(nColsB), alpha, B.GetPointer(), static_cast<int>(B.leadingDimension), C.GetPointer(), static_cast<int>(C.leadingDimension), beta, A.GetPointer(),
						static_cast<int>(A.leadingDimension));
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dgemm(columnMajorLayout, mklOperationsEnum[static_cast<unsigned>(opB)], mklOperationsEnum[static_cast<unsigned>(opC)], static_cast<int>(nRowsB), static_cast<int>(nColsC),
						static_cast<int>(nColsB), alpha, B.GetPointer(), static_cast<int>(B.leadingDimension), C.GetPointer(), static_cast<int>(C.leadingDimension), beta, A.GetPointer(),
						static_cast<int>(A.leadingDimension));
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void BatchedMultiply(MemoryCube<DomainT>& A, const MemoryCube<DomainT>& B, const MemoryCube<DomainT>& C, const std::size_t strideB, const std::size_t strideC, const MatrixOperation opB,
								const MatrixOperation opC, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta)
	{
		const auto nGroups = A.nCubes;

		std::vector<CBLAS_TRANSPOSE> bOperations(nGroups, mklOperationsEnum[static_cast<unsigned>(opB)]);
		std::vector<CBLAS_TRANSPOSE> cOperations(nGroups, mklOperationsEnum[static_cast<unsigned>(opC)]);
		std::vector<int> nRowsA(nGroups, static_cast<int>(A.nRows));
		std::vector<int> nColsA(nGroups, static_cast<int>(A.nCols));
		std::vector<int> nColsB(nGroups, static_cast<int>(B.nCols));
		std::vector<typename DomainTraits<DomainT>::Type> alphas(nGroups, static_cast<float>(alpha));
		std::vector<typename DomainTraits<DomainT>::Type> betas(nGroups, static_cast<float>(beta));
		std::vector<int> lda(nGroups, static_cast<int>(A.leadingDimension));
		std::vector<int> ldb(nGroups, static_cast<int>(B.leadingDimension));
		std::vector<int> ldc(nGroups, static_cast<int>(C.leadingDimension));
		std::vector<int> groupSizes(nGroups, 1);

		std::vector<const typename DomainTraits<DomainT>::Type*> bPointers(nGroups);
		std::vector<const typename DomainTraits<DomainT>::Type*> cPointers(nGroups);
		std::vector<typename DomainTraits<DomainT>::Type*> aPointers(nGroups);
		for (size_t i = 0; i < nGroups; ++i)
		{
			bPointers[i] = reinterpret_cast<typename DomainTraits<DomainT>::Type*>(B.pointer + i * strideB * B.ElementarySize());
			cPointers[i] = reinterpret_cast<typename DomainTraits<DomainT>::Type*>(C.pointer + i * strideC * C.ElementarySize());
			aPointers[i] = reinterpret_cast<typename DomainTraits<DomainT>::Type*>(A.pointer + i * A.nRows * A.nCols * A.ElementarySize());
		}
		if constexpr (DomainT == MathDomain::Float)
			cblas_sgemm_batch(columnMajorLayout, bOperations.data(), cOperations.data(), nRowsA.data(), nColsA.data(), nColsB.data(), alphas.data(), bPointers.data(), ldb.data(), cPointers.data(),
							  ldc.data(), betas.data(), aPointers.data(), lda.data(), static_cast<int>(nGroups), groupSizes.data());
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dgemm_batch(columnMajorLayout, bOperations.data(), cOperations.data(), nRowsA.data(), nColsA.data(), nColsB.data(), alphas.data(), bPointers.data(), ldb.data(), cPointers.data(),
							  ldc.data(), betas.data(), aPointers.data(), lda.data(), static_cast<int>(nGroups), groupSizes.data());
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void Dot(MemoryBuffer<DomainT>& y, const MemoryTile<DomainT>& A, const MemoryBuffer<DomainT>& x, const MatrixOperation opA, const typename DomainTraits<DomainT>::Type alpha,
					const typename DomainTraits<DomainT>::Type beta)
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_sgemv(columnMajorLayout, mklOperationsEnum[static_cast<unsigned>(opA)], static_cast<int>(A.nRows), static_cast<int>(A.nCols), alpha, A.GetPointer(),
						static_cast<int>(A.leadingDimension), x.GetPointer(), 1, beta, y.GetPointer(), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dgemv(columnMajorLayout, mklOperationsEnum[static_cast<unsigned>(opA)], static_cast<int>(A.nRows), static_cast<int>(A.nCols), alpha, A.GetPointer(),
						static_cast<int>(A.leadingDimension), x.GetPointer(), 1, beta, y.GetPointer(), 1);
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void KroneckerProduct(MemoryTile<DomainT>& A, const MemoryBuffer<DomainT>& x, const MemoryBuffer<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha)
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_sger(columnMajorLayout, static_cast<int>(x.size), static_cast<int>(y.size), alpha, x.GetPointer(), 1, y.GetPointer(), 1, A.GetPointer(), static_cast<int>(A.nRows));
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dger(columnMajorLayout, static_cast<int>(x.size), static_cast<int>(y.size), alpha, x.GetPointer(), 1, y.GetPointer(), 1, A.GetPointer(), static_cast<int>(A.nRows));
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT, LinearSystemSolverType SolverT>
	inline bool Solve(const MemoryTile<DomainT>& A, MemoryTile<DomainT>& B, const MatrixOperation opA)
	{
		// Need to copy A, as it will be overwritten by its factorization
		MemoryTile<DomainT> aCopy(A);
		Alloc(aCopy);
		Copy(aCopy, A);

		const auto nra = static_cast<int>(A.nRows);
		const auto lda = static_cast<int>(A.leadingDimension);
		const auto ncb = static_cast<int>(B.nCols);
		const auto ldb = static_cast<int>(B.leadingDimension);

		// Initializes auxiliary value for solver
		int info = 0;

		if constexpr (SolverT == LinearSystemSolverType::Lu)
		{
			// allocate memory for pivoting
			MemoryBuffer<MathDomain::Int> pivot { 0, A.nRows };
			routines::host::Alloc(pivot);

			// Factorize A (and overwrite it with L)
			if constexpr (DomainT == MathDomain::Float)
				sgetrf(&nra, &nra, aCopy.GetPointer(), &lda, pivot.GetPointer(), &info);
			else if constexpr (DomainT == MathDomain::Double)
				dgetrf(&nra, &nra, aCopy.GetPointer(), &lda, pivot.GetPointer(), &info);
			else
				StaticAssertFail<DomainT>();

			if (info != 0)
			{
				routines::host::Free(pivot);
				routines::host::Free(aCopy);
				return false;
			}

			// Solve factorized system
			if constexpr (DomainT == MathDomain::Float)
				sgetrs(&nra, &ncb, aCopy.GetPointer(), &lda, pivot.GetPointer(), B.GetPointer(), &ldb, &info);
			else if constexpr (DomainT == MathDomain::Double)
				dgetrs(&nra, &ncb, aCopy.GetPointer(), &lda, pivot.GetPointer(), B.GetPointer(), &ldb, &info);
			else
				StaticAssertFail<DomainT>();
			if (info != 0)
			{
				routines::host::Free(pivot);
				routines::host::Free(aCopy);
				return false;
			}

			routines::host::Free(pivot);
			routines::host::Free(aCopy);
			return true;
		}
		else if (SolverT == LinearSystemSolverType::Qr)
		{
			// allocate memory for tau
			MemoryBuffer<DomainT> tau { 0, A.nRows };
			routines::host::Alloc(tau);

			static constexpr size_t workBufferMultiple = { 64 };
			const int workSize = static_cast<int>(A.nCols * workBufferMultiple);
			// allocate memory for workBuffer
			MemoryBuffer<DomainT> buffer { 0, static_cast<std::size_t>(workSize) };
			routines::host::Alloc(buffer);

			// A = Q * R
			if constexpr (DomainT == MathDomain::Float)
				sgeqrf(&nra, &nra, aCopy.GetPointer(), &lda, tau.GetPointer(), buffer.GetPointer(), &workSize, &info);
			else if constexpr (DomainT == MathDomain::Double)
				dgeqrf(&nra, &nra, aCopy.GetPointer(), &lda, tau.GetPointer(), buffer.GetPointer(), &workSize, &info);
			else
				StaticAssertFail<DomainT>();
			if (info != 0)
			{
				routines::host::Free(tau);
				routines::host::Free(buffer);
				routines::host::Free(aCopy);
				return false;
			}

			// B = Q^T * B
			if constexpr (DomainT == MathDomain::Float)
				sormqr("L", "T", &nra, &nra, &ncb, aCopy.GetPointer(), &lda, tau.GetPointer(), B.GetPointer(), &ldb, buffer.GetPointer(), &workSize, &info);
			else if constexpr (DomainT == MathDomain::Double)
				dormqr("L", "T", &nra, &nra, &ncb, aCopy.GetPointer(), &lda, tau.GetPointer(), B.GetPointer(), &ldb, buffer.GetPointer(), &workSize, &info);
			else
				StaticAssertFail<DomainT>();
			if (info != 0)
			{
				Free(tau);
				Free(buffer);
				Free(aCopy);
				return false;
			}

			// Solve (x = R \ (Q^T * B))
			if constexpr (DomainT == MathDomain::Float)
				cblas_strsm(columnMajorLayout, CBLAS_SIDE::CblasLeft, CBLAS_UPLO::CblasUpper, mklOperationsEnum[static_cast<unsigned>(opA)], CBLAS_DIAG::CblasNonUnit, nra, nra, 1.0,
							aCopy.GetPointer(), lda, B.GetPointer(), ldb);
			else if constexpr (DomainT == MathDomain::Double)
				cblas_dtrsm(columnMajorLayout, CBLAS_SIDE::CblasLeft, CBLAS_UPLO::CblasUpper, mklOperationsEnum[static_cast<unsigned>(opA)], CBLAS_DIAG::CblasNonUnit, nra, nra, 1.0,
							aCopy.GetPointer(), lda, B.GetPointer(), ldb);
			else
				StaticAssertFail<DomainT>();

			// free memory
			routines::host::Free(tau);
			routines::host::Free(buffer);
			routines::host::Free(aCopy);
			return true;
		}
		else
			StaticAssertFail<SolverT>();
	}

	template<MathDomain DomainT>
	inline void ArgAbsMin(int& argMin, const MemoryBuffer<DomainT>& x)
	{
		if constexpr (DomainT == MathDomain::Float)
			argMin = static_cast<int>(cblas_isamin(static_cast<int>(x.size), x.GetPointer(), 1));
		else if constexpr (DomainT == MathDomain::Double)
			argMin = static_cast<int>(cblas_idamin(static_cast<int>(x.size), x.GetPointer(), 1));
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void ColumnWiseArgAbsMin(MemoryBuffer<DomainT>& argMin, const MemoryTile<DomainT>& A)
	{
		// 1 added for compatibility
		for (size_t j = 0; j < A.nCols; ++j)
		{
			if constexpr (DomainT == MathDomain::Float)
				argMin.GetPointer()[j] = 1 + static_cast<int>(cblas_isamin(static_cast<int>(A.nRows), A.GetPointer() + j * A.nRows, 1));
			else if constexpr (DomainT == MathDomain::Double)
				argMin.GetPointer()[j] = 1 + static_cast<int>(cblas_idamin(static_cast<int>(A.nRows), A.GetPointer() + j * A.nRows, 1));
			else
				StaticAssertFail<DomainT>();
		}
	}

	template<MathDomain DomainT>
	inline void ArgAbsMax(int& argMax, const MemoryBuffer<DomainT>& x)
	{
		if constexpr (DomainT == MathDomain::Float)
			argMax = static_cast<int>(cblas_isamax(static_cast<int>(x.size), x.GetPointer(), 1));
		else if constexpr (DomainT == MathDomain::Double)
			argMax = static_cast<int>(cblas_idamax(static_cast<int>(x.size), x.GetPointer(), 1));
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void ColumnWiseArgAbsMax(MemoryBuffer<DomainT>& argMax, const MemoryTile<DomainT>& A)
	{
		// 1 added for compatibility
		for (size_t j = 0; j < A.nCols; ++j)
		{
			if constexpr (DomainT == MathDomain::Float)
				argMax.GetPointer()[j] = 1 + static_cast<int>(cblas_isamax(static_cast<int>(A.nRows), A.GetPointer() + j * A.nRows, 1));
			else if constexpr (DomainT == MathDomain::Double)
				argMax.GetPointer()[j] = 1 + static_cast<int>(cblas_idamax(static_cast<int>(A.nRows), A.GetPointer() + j * A.nRows, 1));
			else
				StaticAssertFail<DomainT>();
		}
	}

	template<MathDomain DomainT>
	inline void EuclideanNorm(typename DomainTraits<DomainT>::Type& norm, const MemoryBuffer<DomainT>& z)
	{
		if constexpr (DomainT == MathDomain::Float)
			norm = cblas_snrm2(static_cast<int>(z.size), z.GetPointer(), 1);
		else if constexpr (DomainT == MathDomain::Double)
			norm = cblas_dnrm2(static_cast<int>(z.size), z.GetPointer(), 1);
		else
			StaticAssertFail<DomainT>();
	}

}	 // namespace la::routines::blas_lapack

#else

namespace la::routines::blas_lapack
{
	static constexpr auto ProviderT = Provider::BlasLapack;

	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using MemoryTile = buffer::MemoryTile<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using MemoryCube = buffer::MemoryCube<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using SparseMemoryBuffer = buffer::SparseMemoryBuffer<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using SparseMemoryTile = buffer::SparseMemoryTile<ProviderT, DomainT>;

	template<MathDomain DomainT>
	inline void Alloc(MemoryBuffer<DomainT>&)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void Free(MemoryBuffer<DomainT>&)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void Copy(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline bool RandUniform(MemoryBuffer<DomainT>&, const unsigned)
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	inline bool RandNormal(MemoryBuffer<DomainT>&, const unsigned)
	{
		assert(false);
		return false;
	}

	// Blas
	template<MathDomain DomainT>
	inline void Add(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void AddEqual(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void AddEqualMatrix(MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MatrixOperation, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
							   const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void Scale(MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void ScaleColumns(MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void ElementwiseProduct(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void SubMultiply(MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation,
							const MatrixOperation, const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void BatchedMultiply(MemoryCube<DomainT>&, const MemoryCube<DomainT>&, const MemoryCube<DomainT>&, const std::size_t, const std::size_t, const MatrixOperation, const MatrixOperation,
								const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void Dot(MemoryBuffer<DomainT>&, const MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
					const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void KroneckerProduct(MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT, LinearSystemSolverType SolverT>
	inline bool Solve(const MemoryTile<DomainT>&, MemoryTile<DomainT>&, const MatrixOperation)
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	inline void ArgAbsMin(int&, const MemoryBuffer<DomainT>&)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void ColumnWiseArgAbsMin(MemoryBuffer<DomainT>&, const MemoryTile<DomainT>&)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void ArgAbsMax(int&, const MemoryBuffer<DomainT>&)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void ColumnWiseArgAbsMax(MemoryBuffer<DomainT>&, const MemoryTile<DomainT>&)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void EuclideanNorm(typename DomainTraits<DomainT>::Type&, const MemoryBuffer<DomainT>&)
	{
		assert(false);
	}

	// Sparse Blas
	template<MathDomain DomainT>
	inline void SparseAdd(MemoryBuffer<DomainT>&, const SparseMemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void SparseDot(MemoryBuffer<DomainT>&, const SparseMemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
						  const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void SparseMultiply(MemoryTile<DomainT>&, const SparseMemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MatrixOperation, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT, LinearSystemSolverType SolverT>
	inline bool SparseSolve(SparseMemoryTile<DomainT>&, MemoryTile<DomainT>&)
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::blas_lapack

#endif
