
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryCube.h"
#include "Buffers/MemoryTile.h"

#include "Buffers/SparseMemoryBuffer.h"
#include "Buffers/SparseMemoryTile.h"

#include "Enums/MatrixOperation.h"

#ifdef LA_USE_MKL

	#include "Impl/Assert.h"

	#include <mkl.h>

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

	template<MathDomain DomainT>
	using TridiagonalMemoryTile = buffer::TridiagonalMemoryBuffer<ProviderT, DomainT>;

	static constexpr CBLAS_LAYOUT columnMajorLayout = CBLAS_LAYOUT::CblasColMajor;
	static constexpr std::array<CBLAS_TRANSPOSE, 2> operationsEnum = { CBLAS_TRANSPOSE::CblasNoTrans, CBLAS_TRANSPOSE::CblasTrans };
	static constexpr std::array<char, 2> mklOperation = { { 'N', 'T' } };
	static constexpr std::array<const char*, 2> mklOperationGemm = { { "N", "T" } };
	static constexpr char columnMajorOrdering = 'C';

	static constexpr std::array<sparse_operation_t, 2> mklSparseOperations { sparse_operation_t::SPARSE_OPERATION_NON_TRANSPOSE, sparse_operation_t::SPARSE_OPERATION_TRANSPOSE };
	static constexpr matrix_descr sparseMatrixDescriptor { sparse_matrix_type_t::SPARSE_MATRIX_TYPE_GENERAL, sparse_fill_mode_t::SPARSE_FILL_MODE_FULL, sparse_diag_type_t::SPARSE_DIAG_NON_UNIT };

	template<MathDomain DomainT>
	inline void Alloc(MemoryBuffer<DomainT>& buffer) noexcept
	{
		static constexpr int alignmentBits = { 64 };

		// NOLINTNEXTLINE
		buffer.pointer = reinterpret_cast<std::uintptr_t>(mkl_malloc(buffer.TotalSize(), alignmentBits));
	}

	template<MathDomain DomainT>
	inline void Free(MemoryBuffer<DomainT>& buffer) noexcept
	{
		// NOLINTNEXTLINE
		mkl_free(buffer.GetPointer());
	}

	template<MathDomain DomainT>
	inline void Copy(MemoryBuffer<DomainT>& dest, const MemoryBuffer<DomainT>& source) noexcept
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_scopy(static_cast<int>(dest.size), buffer::GetPointer(source), 1, buffer::GetPointer(dest), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dcopy(static_cast<int>(dest.size), buffer::GetPointer(source), 1, buffer::GetPointer(dest), 1);
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline bool RandUniform(MemoryBuffer<DomainT>& buffer, const unsigned seed) noexcept
	{
		VSLStreamStatePtr stream {};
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
	inline bool RandNormal(MemoryBuffer<DomainT>& buffer, const unsigned seed) noexcept
	{
		VSLStreamStatePtr stream {};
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
	inline void Add(MemoryBuffer<DomainT>& z, const MemoryBuffer<DomainT>& x, const MemoryBuffer<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha) noexcept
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
	inline void AddEqual(MemoryBuffer<DomainT>& z, const MemoryBuffer<DomainT>& x, const typename DomainTraits<DomainT>::Type alpha) noexcept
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
							   const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		if (opA != MatrixOperation::None || opB != MatrixOperation::None || std::abs(alpha - 1) > typename DomainTraits<DomainT>::Type(1e-7))
			// not supported
			assert(false);

		AddEqual(A, B, beta);
	}

	template<MathDomain DomainT>
	inline void Scale(MemoryBuffer<DomainT>& z, const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_sscal(static_cast<int>(z.size), alpha, z.GetPointer(), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dscal(static_cast<int>(z.size), alpha, z.GetPointer(), 1);
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void ScaleColumns(MemoryTile<DomainT>& z, const MemoryBuffer<DomainT>& alpha) noexcept
	{
		for (size_t i = 0; i < z.nCols; ++i)
		{
			if constexpr (DomainT == MathDomain::Float)
				cblas_sscal(static_cast<int>(z.nRows), alpha.GetPointer()[i], z.GetPointer() + i * z.nRows, 1);
			else if constexpr (DomainT == MathDomain::Double)
				cblas_dscal(static_cast<int>(z.nRows), alpha.GetPointer()[i], z.GetPointer() + i * z.nRows, 1);
			else
				StaticAssertFail<DomainT>();
		}
	}

	template<MathDomain DomainT>
	inline void ElementwiseProduct(MemoryBuffer<DomainT>& z, const MemoryBuffer<DomainT>& x, const MemoryBuffer<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha) noexcept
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
							const MatrixOperation opB, const MatrixOperation opC, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_sgemm(columnMajorLayout, operationsEnum[static_cast<unsigned>(opB)], operationsEnum[static_cast<unsigned>(opC)], static_cast<int>(nRowsB), static_cast<int>(nColsC),
						static_cast<int>(nColsB), alpha, B.GetPointer(), static_cast<int>(B.leadingDimension), C.GetPointer(), static_cast<int>(C.leadingDimension), beta, A.GetPointer(),
						static_cast<int>(A.leadingDimension));
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dgemm(columnMajorLayout, operationsEnum[static_cast<unsigned>(opB)], operationsEnum[static_cast<unsigned>(opC)], static_cast<int>(nRowsB), static_cast<int>(nColsC),
						static_cast<int>(nColsB), alpha, B.GetPointer(), static_cast<int>(B.leadingDimension), C.GetPointer(), static_cast<int>(C.leadingDimension), beta, A.GetPointer(),
						static_cast<int>(A.leadingDimension));
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void BatchedMultiply(MemoryCube<DomainT>& A, const MemoryCube<DomainT>& B, const MemoryCube<DomainT>& C, const std::size_t strideB, const std::size_t strideC, const MatrixOperation opB,
								const MatrixOperation opC, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_sgemm_batch_strided(columnMajorLayout, operationsEnum[static_cast<unsigned>(opB)], operationsEnum[static_cast<unsigned>(opC)], static_cast<int>(B.nRows), static_cast<int>(C.nCols),
									  static_cast<int>(B.nCols), alpha, B.GetPointer(), static_cast<int>(B.leadingDimension), static_cast<int>(strideB), C.GetPointer(),
									  static_cast<int>(C.leadingDimension), static_cast<int>(strideC), beta, A.GetPointer(), static_cast<int>(A.leadingDimension), static_cast<int>(A.nRows * A.nCols),
									  static_cast<int>(A.nCubes));
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dgemm_batch_strided(columnMajorLayout, operationsEnum[static_cast<unsigned>(opB)], operationsEnum[static_cast<unsigned>(opC)], static_cast<int>(B.nRows), static_cast<int>(C.nCols),
									  static_cast<int>(B.nCols), alpha, B.GetPointer(), static_cast<int>(B.leadingDimension), static_cast<int>(strideB), C.GetPointer(),
									  static_cast<int>(C.leadingDimension), static_cast<int>(strideC), beta, A.GetPointer(), static_cast<int>(A.leadingDimension), static_cast<int>(A.nRows * A.nCols),
									  static_cast<int>(A.nCubes));
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void Dot(MemoryBuffer<DomainT>& y, const MemoryTile<DomainT>& A, const MemoryBuffer<DomainT>& x, const MatrixOperation opA, const typename DomainTraits<DomainT>::Type alpha,
					const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_sgemv(columnMajorLayout, operationsEnum[static_cast<unsigned>(opA)], static_cast<int>(A.nRows), static_cast<int>(A.nCols), alpha, A.GetPointer(),
						static_cast<int>(A.leadingDimension), x.GetPointer(), 1, beta, y.GetPointer(), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dgemv(columnMajorLayout, operationsEnum[static_cast<unsigned>(opA)], static_cast<int>(A.nRows), static_cast<int>(A.nCols), alpha, A.GetPointer(),
						static_cast<int>(A.leadingDimension), x.GetPointer(), 1, beta, y.GetPointer(), 1);
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void BatchedDot(MemoryTile<DomainT>& A, const MemoryCube<DomainT>& B, const MemoryTile<DomainT>& C, const std::size_t strideB, const std::size_t strideC, const MatrixOperation opB,
						   const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_sgemv_batch_strided(columnMajorLayout, operationsEnum[static_cast<unsigned>(opB)], static_cast<int>(B.nRows), static_cast<int>(B.nCols), alpha, B.GetPointer(),
									  static_cast<int>(B.leadingDimension), static_cast<int>(strideB), C.GetPointer(), 1, static_cast<int>(strideC), beta, A.GetPointer(), 1, static_cast<int>(A.nRows),
									  static_cast<int>(B.nCubes));
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dgemv_batch_strided(columnMajorLayout, operationsEnum[static_cast<unsigned>(opB)], static_cast<int>(B.nRows), static_cast<int>(B.nCols), alpha, B.GetPointer(),
									  static_cast<int>(B.leadingDimension), static_cast<int>(strideB), C.GetPointer(), 1, static_cast<int>(strideC), beta, A.GetPointer(), 1, static_cast<int>(A.nRows),
									  static_cast<int>(B.nCubes));
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void KroneckerProduct(MemoryTile<DomainT>& A, const MemoryBuffer<DomainT>& x, const MemoryBuffer<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		if constexpr (DomainT == MathDomain::Float)
			cblas_sger(columnMajorLayout, static_cast<int>(x.size), static_cast<int>(y.size), alpha, x.GetPointer(), 1, y.GetPointer(), 1, A.GetPointer(), static_cast<int>(A.nRows));
		else if constexpr (DomainT == MathDomain::Double)
			cblas_dger(columnMajorLayout, static_cast<int>(x.size), static_cast<int>(y.size), alpha, x.GetPointer(), 1, y.GetPointer(), 1, A.GetPointer(), static_cast<int>(A.nRows));
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void ArgAbsMin(int& argMin, const MemoryBuffer<DomainT>& x) noexcept
	{
		if constexpr (DomainT == MathDomain::Float)
			argMin = static_cast<int>(cblas_isamin(static_cast<int>(x.size), x.GetPointer(), 1));
		else if constexpr (DomainT == MathDomain::Double)
			argMin = static_cast<int>(cblas_idamin(static_cast<int>(x.size), x.GetPointer(), 1));
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void ColumnWiseArgAbsMin(buffer::MemoryBuffer<ProviderT, MathDomain::Int>& argMin, const MemoryTile<DomainT>& A) noexcept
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
	inline void ArgAbsMax(int& argMax, const MemoryBuffer<DomainT>& x) noexcept
	{
		if constexpr (DomainT == MathDomain::Float)
			argMax = static_cast<int>(cblas_isamax(static_cast<int>(x.size), x.GetPointer(), 1));
		else if constexpr (DomainT == MathDomain::Double)
			argMax = static_cast<int>(cblas_idamax(static_cast<int>(x.size), x.GetPointer(), 1));
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void ColumnWiseArgAbsMax(buffer::MemoryBuffer<ProviderT, MathDomain::Int>& argMax, const MemoryTile<DomainT>& A) noexcept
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
	inline void EuclideanNorm(typename DomainTraits<DomainT>::Type& norm, const MemoryBuffer<DomainT>& z) noexcept
	{
		if constexpr (DomainT == MathDomain::Float)
			norm = cblas_snrm2(static_cast<int>(z.size), z.GetPointer(), 1);
		else if constexpr (DomainT == MathDomain::Double)
			norm = cblas_dnrm2(static_cast<int>(z.size), z.GetPointer(), 1);
		else
			StaticAssertFail<DomainT>();
	}

	// Dense Solvers
	template<MathDomain DomainT>
	inline bool LuFactorization(MemoryTile<DomainT>& A, MemoryBuffer<MathDomain::Int>& pivot) noexcept
	{
		int info = 0;

		const auto nra = static_cast<int>(A.nRows);
		const auto nca = static_cast<int>(A.nCols);
		const auto lda = static_cast<int>(A.leadingDimension);

		if constexpr (DomainT == MathDomain::Float)
			info = LAPACKE_sgetrf(LAPACK_COL_MAJOR, nra, nca, A.GetPointer(), lda, pivot.GetPointer());
		else if constexpr (DomainT == MathDomain::Double)
			info = LAPACKE_dgetrf(LAPACK_COL_MAJOR, nra, nca, A.GetPointer(), lda, pivot.GetPointer());
		else
			StaticAssertFail<DomainT>();

		return info == 0;
	}
	template<MathDomain DomainT>
	inline bool LuSolve(const MemoryTile<DomainT>& luFactorization, MemoryTile<DomainT>& rhs, const MemoryBuffer<MathDomain::Int>& pivot, MatrixOperation opA) noexcept
	{
		int info = 0;

		const auto nra = static_cast<int>(luFactorization.nRows);
		const auto lda = static_cast<int>(luFactorization.leadingDimension);
		const auto ncb = static_cast<int>(rhs.nCols);
		const auto ldb = static_cast<int>(rhs.leadingDimension);

		if constexpr (DomainT == MathDomain::Float)
			info = LAPACKE_sgetrs(LAPACK_COL_MAJOR, mklOperation[static_cast<unsigned>(opA)], nra, ncb, luFactorization.GetPointer(), lda, pivot.GetPointer(), rhs.GetPointer(), ldb);
		else if constexpr (DomainT == MathDomain::Double)
			info = LAPACKE_dgetrs(LAPACK_COL_MAJOR, mklOperation[static_cast<unsigned>(opA)], nra, ncb, luFactorization.GetPointer(), lda, pivot.GetPointer(), rhs.GetPointer(), ldb);
		else
			StaticAssertFail<DomainT>();

		return info == 0;
	}

	template<MathDomain DomainT>
	inline bool QrFactorization(MemoryTile<DomainT>& A, MemoryBuffer<DomainT>& tau, MemoryBuffer<DomainT>&) noexcept
	{
		int info = 0;

		const auto nra = static_cast<int>(A.nRows);
		const auto nca = static_cast<int>(A.nCols);
		const auto lda = static_cast<int>(A.leadingDimension);

		// factorize A = Q * R
		if constexpr (DomainT == MathDomain::Float)
			info = LAPACKE_sgeqrf(LAPACK_COL_MAJOR, nra, nca, A.GetPointer(), lda, tau.GetPointer());
		else if constexpr (DomainT == MathDomain::Double)
			info = LAPACKE_dgeqrf(LAPACK_COL_MAJOR, nra, nca, A.GetPointer(), lda, tau.GetPointer());
		else
			StaticAssertFail<DomainT>();

		return info == 0;
	}
	template<MathDomain DomainT>
	inline bool QrSolve(const MemoryTile<DomainT>& qrFactorization, MemoryTile<DomainT>& rhs, const MemoryBuffer<DomainT>& tau, MemoryBuffer<DomainT>&, MatrixOperation opA) noexcept
	{
		const auto nra = static_cast<int>(qrFactorization.nRows);
		const auto nca = static_cast<int>(qrFactorization.nCols);
		const auto lda = static_cast<int>(qrFactorization.leadingDimension);
		const auto ncb = static_cast<int>(rhs.nCols);
		const auto ldb = static_cast<int>(rhs.leadingDimension);

		if constexpr (DomainT == MathDomain::Float)
		{
			// B = Q^T * B
			const auto info = LAPACKE_sormqr(LAPACK_COL_MAJOR, 'L', 'T', nra, ncb, nca, qrFactorization.GetPointer(), lda, tau.GetPointer(), rhs.GetPointer(), ldb);
			if (info != 0)
				return false;

			// solve A * x = B
			// Q * R * x = B,
			// Q^{-1} == Q^T:
			// R * x = Q^T * B
			// x = R^{-1} * Q^T * B
			cblas_strsm(columnMajorLayout, CBLAS_SIDE::CblasLeft, CBLAS_UPLO::CblasUpper, operationsEnum[static_cast<unsigned>(opA)], CBLAS_DIAG::CblasNonUnit, nra, ncb, 1.0f,
						qrFactorization.GetPointer(), lda, rhs.GetPointer(), ldb);
		}
		else if constexpr (DomainT == MathDomain::Double)
		{
			const auto info = LAPACKE_dormqr(LAPACK_COL_MAJOR, 'L', 'T', nra, ncb, nca, qrFactorization.GetPointer(), lda, tau.GetPointer(), rhs.GetPointer(), ldb);
			if (info != 0)
				return false;
			cblas_dtrsm(columnMajorLayout, CBLAS_SIDE::CblasLeft, CBLAS_UPLO::CblasUpper, operationsEnum[static_cast<unsigned>(opA)], CBLAS_DIAG::CblasNonUnit, nra, ncb, 1.0,
						qrFactorization.GetPointer(), lda, rhs.GetPointer(), ldb);
		}
		else
			StaticAssertFail<DomainT>();

		return true;
	}

	// Sparse Blas
	template<MathDomain DomainT>
	inline void AllocateCsrHandle(SparseMemoryTile<DomainT>& A) noexcept
	{
		sparse_matrix_t sparseA;

		[[maybe_unused]] sparse_status_t err;
		if constexpr (DomainT == MathDomain::Float)
			err = mkl_sparse_s_create_csr(&sparseA, sparse_index_base_t::SPARSE_INDEX_BASE_ZERO, static_cast<int>(A.nRows), static_cast<int>(A.nCols), A.GetNonZeroRowsPointer(),
										  A.GetNonZeroRowsPointer() + 1, A.GetNonZeroColumnIndicesPointer(), A.GetPointer());
		else if constexpr (DomainT == MathDomain::Double)
			err = mkl_sparse_d_create_csr(&sparseA, sparse_index_base_t::SPARSE_INDEX_BASE_ZERO, static_cast<int>(A.nRows), static_cast<int>(A.nCols), A.GetNonZeroRowsPointer(),
										  A.GetNonZeroRowsPointer() + 1, A.GetNonZeroColumnIndicesPointer(), A.GetPointer());
		else
			StaticAssertFail<DomainT>();

		// NOLINTNEXTLINE
		A.thirdPartyHandle = reinterpret_cast<std::uintptr_t>(sparseA);
		assert(err == sparse_status_t::SPARSE_STATUS_SUCCESS);
	}

	template<MathDomain DomainT>
	inline void FreeCsrHandle(SparseMemoryTile<DomainT>& A) noexcept
	{
		// NOLINTNEXTLINE
		mkl_sparse_destroy(reinterpret_cast<sparse_matrix_t>(A.thirdPartyHandle));
	}

	// z += x
	template<MathDomain DomainT>
	inline void SparseAddEqual(MemoryBuffer<DomainT>& z, const SparseMemoryBuffer<DomainT>& x, const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		if constexpr (DomainT == MathDomain::Float)
			// NOLINTNEXTLINE
			cblas_saxpyi(static_cast<int>(x.size), alpha, x.GetPointer(), reinterpret_cast<int*>(x.indices), z.GetPointer());
		else if constexpr (DomainT == MathDomain::Double)
			// NOLINTNEXTLINE
			cblas_daxpyi(static_cast<int>(x.size), alpha, x.GetPointer(), reinterpret_cast<int*>(x.indices), z.GetPointer());
		else
			StaticAssertFail<DomainT>();
	}

	template<MathDomain DomainT>
	inline void SparseDot(MemoryBuffer<DomainT>& y, const SparseMemoryTile<DomainT>& A, const MemoryBuffer<DomainT>& x, const MatrixOperation opA, const typename DomainTraits<DomainT>::Type alpha,
						  const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		assert(A.thirdPartyHandle != 0x0);

		[[maybe_unused]] sparse_status_t err;
		if constexpr (DomainT == MathDomain::Float)
			err = mkl_sparse_s_mv(mklSparseOperations[static_cast<std::size_t>(opA)], alpha, reinterpret_cast<sparse_matrix_t>(A.thirdPartyHandle), sparseMatrixDescriptor, x.GetPointer(), beta,
								  y.GetPointer());
		else if constexpr (DomainT == MathDomain::Double)
			err = mkl_sparse_d_mv(mklSparseOperations[static_cast<std::size_t>(opA)], alpha, reinterpret_cast<sparse_matrix_t>(A.thirdPartyHandle), sparseMatrixDescriptor, x.GetPointer(), beta,
								  y.GetPointer());
		else
			StaticAssertFail<DomainT>();
		assert(err == sparse_status_t::SPARSE_STATUS_SUCCESS);
	}

	template<MathDomain DomainT>
	inline void SparseMultiply(MemoryTile<DomainT>& A, const SparseMemoryTile<DomainT>& B, const MemoryTile<DomainT>& C, const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha,
							   const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		assert(B.thirdPartyHandle != 0x0);

		if constexpr (DomainT == MathDomain::Float)
			mkl_sparse_s_mm(mklSparseOperations[static_cast<size_t>(opB)], alpha, reinterpret_cast<sparse_matrix_t>(B.thirdPartyHandle), sparseMatrixDescriptor,
							sparse_layout_t::SPARSE_LAYOUT_COLUMN_MAJOR, C.GetPointer(), static_cast<int>(A.nCols), static_cast<int>(C.leadingDimension), beta, A.GetPointer(),
							static_cast<int>(A.leadingDimension));
		else if constexpr (DomainT == MathDomain::Double)
			mkl_sparse_d_mm(mklSparseOperations[static_cast<size_t>(opB)], alpha, reinterpret_cast<sparse_matrix_t>(B.thirdPartyHandle), sparseMatrixDescriptor,
							sparse_layout_t::SPARSE_LAYOUT_COLUMN_MAJOR, C.GetPointer(), static_cast<int>(A.nCols), static_cast<int>(C.leadingDimension), beta, A.GetPointer(),
							static_cast<int>(A.leadingDimension));
		else
			StaticAssertFail<DomainT>();
	}

	// Pardiso
	inline void PardisoTearDown(void* handle[64], MemoryBuffer<MathDomain::Int>& permutation, const int solverType, const int nRows, std::array<int, 64>& params)
	{
		static constexpr auto maxfct = 1;
		static constexpr auto mnum = 1;
		static constexpr auto phase = -1;
		static constexpr auto msglvl = 0;
		int err;
		pardiso(handle, &maxfct, &mnum, &solverType, &phase, &nRows, nullptr, nullptr, nullptr, permutation.GetPointer(), nullptr, params.data(), &msglvl, nullptr, nullptr, &err);
		assert(err == 0);
	}

	template<MathDomain DomainT>
	inline bool PardisoLuFactorization(void* handle[64], SparseMemoryTile<DomainT>& A, MemoryBuffer<MathDomain::Int>& permutation, std::array<int, 64>& params) noexcept
	{
		static constexpr auto maxfct = 1;
		static constexpr auto mnum = 1;
		static constexpr auto phase = 12;
		static constexpr auto msglvl = 0;
		static constexpr auto type = 11;	// real and non-symmetric
		static constexpr auto nRhs = 0;
		const auto n = static_cast<int>(A.nRows);

		int err;
		pardiso(handle, &maxfct, &mnum, &type, &phase, &n, A.GetPointer(), A.GetNonZeroRowsPointer(), A.GetNonZeroColumnIndicesPointer(), permutation.GetPointer(), &nRhs, params.data(), &msglvl,
				nullptr, nullptr, &err);
		return err == 0;
	}
	template<MathDomain DomainT>
	inline bool PardisoLuSolve(void* handle[64], const SparseMemoryTile<DomainT>& A, MemoryTile<DomainT>& rhs, MemoryTile<DomainT>& solution, MemoryBuffer<MathDomain::Int>& permutation,
							   std::array<int, 64>& params) noexcept
	{
		static constexpr auto maxfct = 1;
		static constexpr auto mnum = 1;
		static constexpr auto phase = 33;
		static constexpr auto msglvl = 0;
		static constexpr auto type = 11;	// real and non-symmetric
		const auto n = static_cast<int>(A.nRows);
		const auto nRhs = static_cast<int>(rhs.nCols);

		int err;
		pardiso(handle, &maxfct, &mnum, &type, &phase, &n, A.GetPointer(), A.GetNonZeroRowsPointer(), A.GetNonZeroColumnIndicesPointer(), permutation.GetPointer(), &nRhs, params.data(), &msglvl,
				rhs.GetPointer(), solution.GetPointer(), &err);
		return err == 0;
	}

	// Tridiagonal solve
	template<MathDomain DomainT>
	inline bool LuFactorization(TridiagonalMemoryTile<DomainT>& A, MemoryBuffer<DomainT>& secondUpperDiagonal, MemoryBuffer<MathDomain::Int>& pivot) noexcept
	{
		int info = 0;

		const auto nra = static_cast<int>(A.diagonal.size);

		if constexpr (DomainT == MathDomain::Float)
			info = LAPACKE_sgttrf(nra, A.lowerDiagonal.GetPointer() + 1, A.diagonal.GetPointer(), A.upperDiagonal.GetPointer(), secondUpperDiagonal.GetPointer(), pivot.GetPointer());
		else if constexpr (DomainT == MathDomain::Double)
			info = LAPACKE_dgttrf(nra, A.lowerDiagonal.GetPointer() + 1, A.diagonal.GetPointer(), A.upperDiagonal.GetPointer(), secondUpperDiagonal.GetPointer(), pivot.GetPointer());
		else
			StaticAssertFail<DomainT>();

		return info == 0;
	}
	template<MathDomain DomainT>
	inline bool LuSolve(const TridiagonalMemoryTile<DomainT>& lu, MemoryBuffer<DomainT>& secondUpperDiagonal, MemoryTile<DomainT>& rhs, MemoryBuffer<MathDomain::Int>& pivot,
						MatrixOperation opA) noexcept
	{
		int info = 0;

		const auto nra = static_cast<int>(lu.diagonal.size);
		const auto ncb = static_cast<int>(rhs.nCols);
		const auto ldb = static_cast<int>(rhs.leadingDimension);

		if constexpr (DomainT == MathDomain::Float)
			info = LAPACKE_sgttrs(LAPACK_COL_MAJOR, mklOperation[static_cast<unsigned>(opA)], nra, ncb, lu.lowerDiagonal.GetPointer() + 1, lu.diagonal.GetPointer(), lu.upperDiagonal.GetPointer(),
								  secondUpperDiagonal.GetPointer(), pivot.GetPointer(), rhs.GetPointer(), ldb);
		else if constexpr (DomainT == MathDomain::Double)
			info = LAPACKE_dgttrs(LAPACK_COL_MAJOR, mklOperation[static_cast<unsigned>(opA)], nra, ncb, lu.lowerDiagonal.GetPointer() + 1, lu.diagonal.GetPointer(), lu.upperDiagonal.GetPointer(),
								  secondUpperDiagonal.GetPointer(), pivot.GetPointer(), rhs.GetPointer(), ldb);
		else
			StaticAssertFail<DomainT>();

		return info == 0;
	}

	template<MathDomain DomainT>
	inline void Transpose(MemoryTile<DomainT>& out, const MemoryTile<DomainT>& in) noexcept
	{
		constexpr auto one = typename DomainTraits<DomainT>::Type(1);

		if (out.pointer == in.pointer)
		{
			if constexpr (DomainT == MathDomain::Float)
				mkl_simatcopy('C', 'T', in.nRows, in.nCols, one, out.GetPointer(), in.leadingDimension, in.nCols);
			else if constexpr (DomainT == MathDomain::Double)
				mkl_dimatcopy('C', 'T', in.nRows, in.nCols, one, out.GetPointer(), in.leadingDimension, in.nCols);
			else
				StaticAssertFail<DomainT>();
		}
		else
		{
			if constexpr (DomainT == MathDomain::Float)
				mkl_somatcopy('C', 'T', in.nRows, in.nCols, one, in.GetPointer(), in.leadingDimension, out.GetPointer(), out.leadingDimension);
			else if constexpr (DomainT == MathDomain::Double)
				mkl_domatcopy('C', 'T', in.nRows, in.nCols, one, in.GetPointer(), in.leadingDimension, out.GetPointer(), out.leadingDimension);
			else
				StaticAssertFail<DomainT>();
		}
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
	inline void Alloc(MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void Free(MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void Copy(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline bool RandUniform(MemoryBuffer<DomainT>&, const unsigned) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	inline bool RandNormal(MemoryBuffer<DomainT>&, const unsigned) noexcept
	{
		assert(false);
		return false;
	}

	// Blas
	template<MathDomain DomainT>
	inline void Add(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void AddEqual(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void AddEqualMatrix(MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MatrixOperation, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
							   const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void Scale(MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void ScaleColumns(MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void ElementwiseProduct(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void SubMultiply(MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation,
							const MatrixOperation, const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void BatchedMultiply(MemoryCube<DomainT>&, const MemoryCube<DomainT>&, const MemoryCube<DomainT>&, const std::size_t, const std::size_t, const MatrixOperation, const MatrixOperation,
								const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void Dot(MemoryBuffer<DomainT>&, const MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
					const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}
	template<MathDomain DomainT>
	inline void BatchedDot(MemoryTile<DomainT>&, const MemoryCube<DomainT>&, const MemoryTile<DomainT>&, const std::size_t, const std::size_t, const MatrixOperation,
						   const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void KroneckerProduct(MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void ArgAbsMin(int&, const MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void ColumnWiseArgAbsMin(buffer::MemoryBuffer<ProviderT, MathDomain::Int>&, const MemoryTile<DomainT>&) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void ArgAbsMax(int&, const MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void ColumnWiseArgAbsMax(buffer::MemoryBuffer<ProviderT, MathDomain::Int>&, const MemoryTile<DomainT>&) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void EuclideanNorm(typename DomainTraits<DomainT>::Type&, const MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
	}

	// Dense Solvers
	template<MathDomain DomainT>
	inline bool LuFactorization(MemoryTile<DomainT>&, MemoryBuffer<MathDomain::Int>&) noexcept
	{
		assert(false);
		return false;
	}
	template<MathDomain DomainT>
	inline bool LuSolve(const MemoryTile<DomainT>&, MemoryTile<DomainT>&, const MemoryBuffer<MathDomain::Int>&, MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}
	template<Provider ProviderT, MathDomain DomainT>
	inline bool QrFactorization(buffer::MemoryTile<ProviderT, DomainT>&, buffer::MemoryBuffer<ProviderT, DomainT>&) noexcept
	{
		assert(false);
		return false;
	}
	template<Provider ProviderT, MathDomain DomainT>
	inline bool QrSolve(const buffer::MemoryTile<ProviderT, DomainT>&, buffer::MemoryTile<ProviderT, DomainT>&, const buffer::MemoryBuffer<ProviderT, DomainT>&, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}

	// Sparse Blas
	template<MathDomain DomainT>
	inline void AllocateCsrHandle(SparseMemoryTile<DomainT>&) noexcept
	{
		assert(false);
	}
	template<MathDomain DomainT>
	inline void FreeCsrHandle(SparseMemoryTile<DomainT>&) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void SparseAddEqual(MemoryBuffer<DomainT>&, const SparseMemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void SparseDot(MemoryBuffer<DomainT>&, const SparseMemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
						  const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void SparseMultiply(MemoryTile<DomainT>&, const SparseMemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
							   const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

	template<MathDomain DomainT>
	inline void Transpose(MemoryTile<DomainT>&, const MemoryTile<DomainT>&) noexcept
	{
		assert(false);
	}
}	 // namespace la::routines::mkl

#endif
