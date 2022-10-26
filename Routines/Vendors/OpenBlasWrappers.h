
#pragma once

#ifdef LA_USE_OPEN_BLAS

	#include "Buffers/MemoryBuffer.h"
	#include "Buffers/MemoryTile.h"
	#include "Buffers/MemoryCube.h"

	#include "Buffers/SparseMemoryBuffer.h"
	#include "Buffers/SparseMemoryTile.h"

	#include "Enums/MatrixOperation.h"
	#include "Enums/LinearSystemSolverType.h"

	#include "Routines/MemoryManager.h"

	#include "Impl/Assert.h"

	#include <cblas.h>
	#include <lapacke_mangling.h>
	#include <lapacke.h>

	#include <array>
	#include <vector>

namespace la::routines::open_blas
{
	static constexpr auto ProviderT = Provider::OpenBlas;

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
	static constexpr std::array<char, 2> operations = { { 'N', 'T' } };
	static constexpr std::array<CBLAS_TRANSPOSE, 2> operationsEnum = { CBLAS_TRANSPOSE::CblasNoTrans, CBLAS_TRANSPOSE::CblasTrans };
	static constexpr char columnMajorOrdering = 'C';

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
		const auto nGroups = A.nCubes;

		std::vector<CBLAS_TRANSPOSE> bOperations(nGroups, operationsEnum[static_cast<unsigned>(opB)]);
		std::vector<CBLAS_TRANSPOSE> cOperations(nGroups, operationsEnum[static_cast<unsigned>(opC)]);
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
			info = LAPACKE_sgetrs(LAPACK_COL_MAJOR, operations[static_cast<unsigned>(opA)], nra, ncb, luFactorization.GetPointer(), lda, pivot.GetPointer(), rhs.GetPointer(), ldb);
		else if constexpr (DomainT == MathDomain::Double)
			info = LAPACKE_dgetrs(LAPACK_COL_MAJOR, operations[static_cast<unsigned>(opA)], nra, ncb, luFactorization.GetPointer(), lda, pivot.GetPointer(), rhs.GetPointer(), ldb);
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

}	 // namespace la::routines::open_blas

#else

namespace la::routines::open_blas
{
	static constexpr auto ProviderT = Provider::OpenBlas;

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
	template<MathDomain DomainT>
	inline bool QrFactorization(MemoryTile<DomainT>&, MemoryBuffer<DomainT>&, MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}
	template<MathDomain DomainT>
	inline bool QrSolve(const MemoryTile<DomainT>&, MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, MemoryBuffer<DomainT>&, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}

	// Sparse Blas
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
	inline void SparseMultiply(MemoryTile<DomainT>&, const SparseMemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MatrixOperation, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
	}

}	 // namespace la::routines::open_blas

#endif
