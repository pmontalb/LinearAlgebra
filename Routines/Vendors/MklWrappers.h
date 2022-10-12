
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryCube.h"
#include "Buffers/MemoryTile.h"

#include "Buffers/SparseMemoryBuffer.h"
#include "Buffers/SparseMemoryTile.h"

#include "Enums/LinearSystemSolverType.h"
#include "Enums/MatrixOperation.h"

#ifdef LA_USE_MKL

	#include "Assert.h"

	#include <mkl/mkl.h>

	#include <array>
	#include <vector>

namespace la::routines::mkl
{
	static constexpr auto ProviderT = Provider::Mkl;
	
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
	static constexpr std::array<char, 2> mklOperation = { { 'N', 'T' } };
	static constexpr std::array<const char*, 2> mklOperationGemm = { { "N", "T" } };
	static constexpr char columnMajorOrdering = 'C';

	static constexpr std::array<sparse_operation_t, 2> mklSparseOperations { sparse_operation_t::SPARSE_OPERATION_NON_TRANSPOSE, sparse_operation_t::SPARSE_OPERATION_TRANSPOSE };
	static constexpr matrix_descr sparseMatrixDescriptor { sparse_matrix_type_t::SPARSE_MATRIX_TYPE_GENERAL, sparse_fill_mode_t::SPARSE_FILL_MODE_FULL, sparse_diag_type_t::SPARSE_DIAG_NON_UNIT };

	template<MathDomain DomainT>
	inline void Alloc(MemoryBuffer<DomainT>& buffer)
	{
		static constexpr int alignmentBits = { 64 };

		buffer.pointer = reinterpret_cast<std::uintptr_t>(MKL_malloc(buffer.TotalSize(), alignmentBits));
		assert(buffer.pointer != 0);
	}

	template<MathDomain DomainT>
	inline void Free(MemoryBuffer<DomainT>& buffer)
	{
		MKL_free(reinterpret_cast<void*>(buffer.pointer));
	}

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

	template<MathDomain DomainT>
	inline bool RandUniform(MemoryBuffer<DomainT>& buffer, const unsigned seed)
	{
		VSLStreamStatePtr stream;
		vslNewStream(&stream, VSL_BRNG_MT19937, seed);

		constexpr auto zero = typename DomainTraits<DomainT>::Type(0);
		constexpr auto one = typename DomainTraits<DomainT>::Type(1);

		int err;
		if constexpr (DomainT == MathDomain::Float)
			err = vsRngUniform(VSL_RNG_METHOD_UNIFORMBITS_STD, stream, static_cast<int>(buffer.size), buffer::GetPointer(buffer), zero, one);
		else if constexpr (DomainT == MathDomain::Double)
			err = vdRngUniform(VSL_RNG_METHOD_UNIFORMBITS_STD, stream, static_cast<int>(buffer.size), buffer::GetPointer(buffer), zero, one);
		else
			StaticAssertFail<DomainT>();

		vslDeleteStream(&stream);

		return err == 0;
	}

	template<MathDomain DomainT>
	inline bool RandNormal(MemoryBuffer<DomainT>& buffer, const unsigned seed)
	{
		VSLStreamStatePtr stream;
		vslNewStream(&stream, VSL_BRNG_MT19937, seed);

		constexpr auto zero = typename DomainTraits<DomainT>::Type(0);
		constexpr auto one = typename DomainTraits<DomainT>::Type(1);

		int err;
		if constexpr (DomainT == MathDomain::Float)
			err = vsRngGaussian(VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2, stream, static_cast<int>(buffer.size), buffer::GetPointer(buffer), zero, one);
		else if constexpr (DomainT == MathDomain::Double)
			err = vdRngGaussian(VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2, stream, static_cast<int>(buffer.size), buffer::GetPointer(buffer), zero, one);
		else
			StaticAssertFail<DomainT>();

		vslDeleteStream(&stream);

		return err == 0;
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
	inline void AddEqualMatrix(MemoryTile<DomainT>& A, const MemoryTile<DomainT>& B, const MatrixOperation opA, const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha,
							   const typename DomainTraits<DomainT>::Type beta)
	{
		if constexpr (DomainT == MathDomain::Float)
			MKL_Somatadd(columnMajorOrdering, mklOperation[static_cast<std::size_t>(opA)], mklOperation[static_cast<std::size_t>(opB)], A.nRows, A.nCols, alpha, buffer::GetPointer(A),
						 A.leadingDimension, beta, buffer::GetPointer(B), B.leadingDimension, buffer::GetPointer(A), A.leadingDimension);
		else if constexpr (DomainT == MathDomain::Double)
			MKL_Domatadd(columnMajorOrdering, mklOperation[static_cast<std::size_t>(opA)], mklOperation[static_cast<std::size_t>(opB)], A.nRows, A.nCols, alpha, buffer::GetPointer(A),
						 A.leadingDimension, beta, buffer::GetPointer(B), B.leadingDimension, buffer::GetPointer(A), A.leadingDimension);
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
	inline void ElementwiseProduct(MemoryBuffer<DomainT>& z, const MemoryBuffer<DomainT>& x, const MemoryBuffer<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha)
	{
		if constexpr (DomainT == MathDomain::Float)
			vsMul(static_cast<int>(z.size), x.GetPointer(), y.GetPointer(), z.GetPointer());
		else if constexpr (DomainT == MathDomain::Double)
			vdMul(static_cast<int>(z.size), x.GetPointer(), y.GetPointer(), z.GetPointer());
		else
			StaticAssertFail<DomainT>();

		Scale<DomainT>(z, alpha);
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
			Alloc(pivot);

			// Factorize A (and overwrite it with L)
			if constexpr (DomainT == MathDomain::Float)
				sgetrf(&nra, &nra, aCopy.GetPointer(), &lda, pivot.GetPointer(), &info);
			else if constexpr (DomainT == MathDomain::Double)
				dgetrf(&nra, &nra, aCopy.GetPointer(), &lda, pivot.GetPointer(), &info);
			else
				StaticAssertFail<DomainT>();

			if (info != 0)
			{
				Free(pivot);
				Free(aCopy);
				return false;
			}

			// Solve factorized system
			if constexpr (DomainT == MathDomain::Float)
				sgetrs(mklOperationGemm[static_cast<unsigned>(opA)], &nra, &ncb, aCopy.GetPointer(), &lda, pivot.GetPointer(), B.GetPointer(), &ldb, &info);
			else if constexpr (DomainT == MathDomain::Double)
				dgetrs(mklOperationGemm[static_cast<unsigned>(opA)], &nra, &ncb, aCopy.GetPointer(), &lda, pivot.GetPointer(), B.GetPointer(), &ldb, &info);
			else
				StaticAssertFail<DomainT>();
			if (info != 0)
			{
				Free(pivot);
				Free(aCopy);
				return false;
			}

			Free(pivot);
			Free(aCopy);
			return true;
		}
		else if (SolverT == LinearSystemSolverType::Qr)
		{
			// allocate memory for tau
			MemoryBuffer<DomainT> tau { 0, A.nRows };
			Alloc(tau);

			static constexpr size_t workBufferMultiple = { 64 };
			const int workSize = static_cast<int>(A.nCols * workBufferMultiple);
			// allocate memory for workBuffer
			MemoryBuffer<DomainT> buffer { 0, static_cast<std::size_t>(workSize) };
			Alloc(buffer);

			// A = Q * R
			if constexpr (DomainT == MathDomain::Float)
				sgeqrf(&nra, &nra, aCopy.GetPointer(), &lda, tau.GetPointer(), buffer.GetPointer(), &workSize, &info);
			else if constexpr (DomainT == MathDomain::Double)
				dgeqrf(&nra, &nra, aCopy.GetPointer(), &lda, tau.GetPointer(), buffer.GetPointer(), &workSize, &info);
			else
				StaticAssertFail<DomainT>();
			if (info != 0)
			{
				Free(tau);
				Free(buffer);
				Free(aCopy);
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
			Free(tau);
			Free(buffer);
			Free(aCopy);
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

	// Sparse Blas
	template<MathDomain DomainT>
	inline void AllocateCsrHandle(SparseMemoryTile<DomainT>& A)
	{
		sparse_matrix_t sparseA;

		if constexpr (DomainT == MathDomain::Float)
			mkl_sparse_s_create_csr(&sparseA, sparse_index_base_t::SPARSE_INDEX_BASE_ZERO, static_cast<int>(A.nRows), static_cast<int>(A.nCols), A.nNonZeroRows.GetPointer(),
									A.nNonZeroRows.GetPointer() + 1, A.nonZeroColumnIndices.GetPointer(), A.GetPointer());
		else if constexpr (DomainT == MathDomain::Double)
			mkl_sparse_d_create_csr(&sparseA, sparse_index_base_t::SPARSE_INDEX_BASE_ZERO, static_cast<int>(A.nRows), static_cast<int>(A.nCols), A.nNonZeroRows.GetPointer(),
									A.nNonZeroRows.GetPointer() + 1, A.nonZeroColumnIndices.GetPointer(), A.GetPointer());
		else
			StaticAssertFail<DomainT>();

		// NOLINTNEXTLINE
		A.thirdPartyHandle = reinterpret_cast<std::uintptr_t>(sparseA);
	}

	template<MathDomain DomainT>
	inline void DestroyCsrHandle(SparseMemoryTile<DomainT>& A)
	{
		// NOLINTNEXTLINE
		mkl_sparse_destroy(reinterpret_cast<sparse_matrix_t>(A.thirdPartyHandle));
	}

	template<MathDomain DomainT>
	inline void SparseAdd(MemoryBuffer<DomainT>& z, const SparseMemoryBuffer<DomainT>& x, const MemoryBuffer<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha)
	{
		Copy(z, y);

		if constexpr (DomainT == MathDomain::Float)
			cblas_saxpyi(static_cast<int>(x.size), alpha, x.GetPointer(), reinterpret_cast<int*>(x.indices), z.GetPointer());
		else if constexpr (DomainT == MathDomain::Double)
			cblas_daxpyi(static_cast<int>(x.size), alpha, x.GetPointer(), reinterpret_cast<int*>(x.indices), z.GetPointer());
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void SparseDot(MemoryBuffer<DomainT>& y, const SparseMemoryTile<DomainT>& A, const MemoryBuffer<DomainT>& x, const MatrixOperation opA, const typename DomainTraits<DomainT>::Type alpha,
						  const typename DomainTraits<DomainT>::Type beta)
	{
		if (A.thirdPartyHandle == 0x0)
			AllocateCsrHandle(A);

		if constexpr (DomainT == MathDomain::Float)
			mkl_sparse_s_mv(mklSparseOperations[static_cast<std::size_t>(opA)], alpha, reinterpret_cast<sparse_matrix_t>(A.thirdPartyHandle), sparseMatrixDescriptor, x.GetPointer(), beta,
							y.GetPointer());
		else if constexpr (DomainT == MathDomain::Double)
			mkl_sparse_d_mv(mklSparseOperations[static_cast<std::size_t>(opA)], alpha, reinterpret_cast<sparse_matrix_t>(A.thirdPartyHandle), sparseMatrixDescriptor, x.GetPointer(), beta,
							y.GetPointer());
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void SparseMultiply(MemoryTile<DomainT>& A, const SparseMemoryTile<DomainT>& B, const MemoryTile<DomainT>& C, const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha)
	{
		if (B.thirdPartyHandle == 0)
			AllocateCsrHandle(B);

		static constexpr auto zero = typename DomainTraits<DomainT>::Type(0);

		if constexpr (DomainT == MathDomain::Float)
			mkl_sparse_s_mm(mklSparseOperations[static_cast<size_t>(opB)], alpha, reinterpret_cast<sparse_matrix_t>(B.thirdPartyHandle), sparseMatrixDescriptor,
							sparse_layout_t::SPARSE_LAYOUT_COLUMN_MAJOR, C.GetPointer(), static_cast<int>(A.nCols), static_cast<int>(C.leadingDimension), zero, A.GetPointer(),
							static_cast<int>(A.leadingDimension));
		else if constexpr (DomainT == MathDomain::Double)
			mkl_sparse_d_mm(mklSparseOperations[static_cast<size_t>(opB)], alpha, reinterpret_cast<sparse_matrix_t>(B.thirdPartyHandle), sparseMatrixDescriptor,
							sparse_layout_t::SPARSE_LAYOUT_COLUMN_MAJOR, C.GetPointer(), static_cast<int>(A.nCols), static_cast<int>(C.leadingDimension), zero, A.GetPointer(),
							static_cast<int>(A.leadingDimension));
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT, LinearSystemSolverType SolverT>
	inline bool SparseSolve(SparseMemoryTile<DomainT>& A, MemoryTile<DomainT>& B)
	{
		if (A.thirdPartyHandle == 0)
			AllocateCsrHandle<MathDomain::Float>(A);

		SparseMemoryTile<DomainT> aCopy(A);
		aCopy.pointer = 0;
		Alloc(aCopy);

		if constexpr (SolverT == LinearSystemSolverType::Qr)
		{
			auto err = mkl_sparse_qr_reorder(reinterpret_cast<sparse_matrix_t>(A.thirdPartyHandle), sparseMatrixDescriptor);
			if (err != SPARSE_STATUS_SUCCESS)
				return false;

			err = mkl_sparse_s_qr_factorize(reinterpret_cast<sparse_matrix_t>(A.thirdPartyHandle), aCopy.GetPointer());
			if (err != SPARSE_STATUS_SUCCESS)
				return false;

			err = mkl_sparse_s_qr_solve(SPARSE_OPERATION_NON_TRANSPOSE, reinterpret_cast<sparse_matrix_t>(A.thirdPartyHandle), aCopy.GetPointer(), SPARSE_LAYOUT_COLUMN_MAJOR,
										static_cast<int>(B.nCols), B.GetPointer(), static_cast<int>(B.leadingDimension), B.GetPointer(), static_cast<int>(B.leadingDimension));
			if (err != SPARSE_STATUS_SUCCESS)
				return false;
		}
		else
			StaticAssertFail<SolverT>();

		return true;
	}

}	 // namespace la::routines::mkl

#else

namespace la::routines::mkl
{
	static constexpr auto ProviderT = Provider::Mkl;
	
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
	inline void SubMultiply(MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const std::size_t, const std::size_t, const std::size_t,
							const MatrixOperation, const MatrixOperation, const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void BatchedMultiply(MemoryCube<DomainT>&, const MemoryCube<DomainT>&, const MemoryCube<DomainT>&, const std::size_t, const std::size_t, const MatrixOperation,
								const MatrixOperation, const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type)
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
}	 // namespace la::routines::mkl

#endif
