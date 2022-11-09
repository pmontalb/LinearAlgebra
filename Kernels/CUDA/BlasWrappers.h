
#pragma once

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryCube.h"
#include "Buffers/MemoryTile.h"
#include "Buffers/SparseMemoryBuffer.h"
#include "Buffers/SparseMemoryCube.h"
#include "Buffers/SparseMemoryTile.h"
#include "Buffers/TridiagonalMemoryBuffer.h"
#include "Buffers/TridiagonalMemoryTile.h"

#include "Enums/MatrixOperation.h"

#include "Utilities.h"

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	using MemoryTile = buffer::MemoryTile<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using MemoryCube = buffer::MemoryCube<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using SparseMemoryBuffer = buffer::SparseMemoryBuffer<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using SparseMemoryTile = buffer::SparseMemoryTile<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using SparseMemoryCube = buffer::SparseMemoryCube<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using TridiagonalMemoryBuffer = buffer::TridiagonalMemoryBuffer<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using TridiagonalMemoryTile = buffer::TridiagonalMemoryTile<ProviderT, DomainT>;

	template<MathDomain DomainT>
	[[nodiscard]] bool Add(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool AddEqual(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool AddEqualMatrix(MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MatrixOperation, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
									  const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool Scale(MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool ScaleColumns(MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool ElementWiseProduct(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool SubMultiply(MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation,
								   const MatrixOperation, const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedMultiply(MemoryCube<DomainT>&, const MemoryCube<DomainT>&, const MemoryCube<DomainT>&, const std::size_t, const std::size_t, const MatrixOperation, const MatrixOperation,
									   const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool Dot(MemoryBuffer<DomainT>&, const MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
						   const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedDot(MemoryTile<DomainT>&, const MemoryCube<DomainT>&, const MemoryTile<DomainT>&, const std::size_t, const std::size_t, const MatrixOperation,
								  const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool KroneckerProduct(MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool ArgAbsMin(int&, const MemoryBuffer<DomainT>&) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool ColumnWiseArgAbsMin(buffer::MemoryBuffer<Provider::cuBlas, MathDomain::Int>&, const MemoryTile<DomainT>&) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool ArgAbsMax(int&, const MemoryBuffer<DomainT>&) noexcept;
	template<MathDomain DomainT>
	[[nodiscard]] bool ColumnWiseArgAbsMax(buffer::MemoryBuffer<Provider::cuBlas, MathDomain::Int>&, const MemoryTile<DomainT>&) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool EuclideanNorm(typename DomainTraits<DomainT>::Type&, const MemoryBuffer<DomainT>&) noexcept;

	// Dense Solvers
	template<MathDomain DomainT>
	[[nodiscard]] bool LuFactorization(MemoryTile<DomainT>&, MemoryBuffer<MathDomain::Int>&) noexcept;
	template<MathDomain DomainT>
	[[nodiscard]] bool LuSolve(const MemoryTile<DomainT>&, MemoryTile<DomainT>&, const MemoryBuffer<MathDomain::Int>&, const MatrixOperation) noexcept;
	template<MathDomain DomainT>
	[[nodiscard]] bool QrFactorization(MemoryTile<DomainT>&, MemoryBuffer<DomainT>&, MemoryBuffer<DomainT>&) noexcept;
	template<MathDomain DomainT>
	[[nodiscard]] bool QrSolve(const MemoryTile<DomainT>&, MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, MemoryBuffer<DomainT>&, const MatrixOperation) noexcept;

	// Sparse Blas
	template<MathDomain DomainT>
	[[nodiscard]] bool AllocateCsrHandle(SparseMemoryTile<DomainT>& A) noexcept;
	template<MathDomain DomainT>
	[[nodiscard]] bool FreeCsrHandle(SparseMemoryTile<DomainT>& A) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool SparseAddEqual(MemoryBuffer<DomainT>&, const SparseMemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool SparseDot(MemoryBuffer<DomainT>&, const SparseMemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, MemoryBuffer<DomainT>&, const MatrixOperation,
								 const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept;
	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedSparseDot(MemoryTile<DomainT>&, const SparseMemoryCube<DomainT>&, const MemoryTile<DomainT>&, const std::size_t, const std::size_t, const std::size_t,
										const MatrixOperation, const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool SparseMultiply(MemoryTile<DomainT>&, const SparseMemoryTile<DomainT>&, const MemoryTile<DomainT>&, MemoryBuffer<DomainT>&, const bool, const MatrixOperation,
									  const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept;
	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedSparseMultiply(MemoryCube<DomainT>&, const SparseMemoryCube<DomainT>&, const MemoryCube<DomainT>&, MemoryBuffer<DomainT>&, const bool, const std::size_t,
											 const std::size_t, const std::size_t, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
											 const typename DomainTraits<DomainT>::Type) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool SparseQrSolve(const SparseMemoryTile<DomainT>& A, const MemoryTile<DomainT>& b, MemoryTile<DomainT>& x);

	// Tridiagonal BLAS
	template<MathDomain DomainT>
	[[nodiscard]] bool Dot(MemoryBuffer<DomainT>& y, const TridiagonalMemoryBuffer<DomainT>& T, const MemoryBuffer<DomainT>& x, const MatrixOperation opA,
						   const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta);
	template<MathDomain DomainT>
	[[nodiscard]] bool Multiply(MemoryTile<DomainT>& A, const TridiagonalMemoryBuffer<DomainT>& B, const MemoryTile<DomainT>& C, const MatrixOperation opA,
								const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta);
	template<MathDomain DomainT>
	[[nodiscard]] bool ThomasAlgorithm(buffer::MemoryTile<ProviderT, DomainT>& out, const TridiagonalMemoryBuffer<DomainT>& A, const buffer::MemoryTile<ProviderT, DomainT>& rhs,
									   buffer::MemoryBuffer<ProviderT, DomainT>& workBuffer, const MatrixOperation opB) noexcept;
	template<MathDomain DomainT>
	[[nodiscard]] bool LuSolve(buffer::MemoryTile<ProviderT, DomainT>& out, const TridiagonalMemoryBuffer<DomainT>& A, buffer::MemoryBuffer<ProviderT, DomainT>& workBuffer,
							   const MatrixOperation opB) noexcept;
	template<MathDomain DomainT>
	[[nodiscard]] bool Transpose(MemoryTile<DomainT>&, const MemoryTile<DomainT>&) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedTridiagonalSolver(buffer::MemoryTile<ProviderT, DomainT>& out, TridiagonalMemoryTile<DomainT>& A, buffer::MemoryBuffer<ProviderT, DomainT>& workBuffer,
												const MatrixOperation opB) noexcept;
	template<MathDomain DomainT>
	[[nodiscard]] bool InterleavedThomasAlgorithm(buffer::MemoryTile<ProviderT, DomainT>& out, TridiagonalMemoryTile<DomainT>& A, buffer::MemoryBuffer<ProviderT, DomainT>& workBuffer,
												  const MatrixOperation opB) noexcept;

	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedTransposedKroneckerProduct(MemoryCube<DomainT>& T, const MemoryTile<DomainT>& x, const MemoryTile<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha);

	REGISTER_TEMPLATE_3_1(extern, Add, MemoryBuffer, const MemoryBuffer, const MemoryBuffer, );
	REGISTER_TEMPLATE_2_1(extern, AddEqual, MemoryBuffer, const MemoryBuffer, );
	REGISTER_TEMPLATE_2_X_2(extern, AddEqualMatrix, MemoryTile, const MemoryTile, const MatrixOperation COMMA const MatrixOperation);
	REGISTER_TEMPLATE_1_1(extern, Scale, MemoryBuffer, );
	REGISTER_TEMPLATE_2(extern, ScaleColumns, MemoryTile, const MemoryBuffer, );
	REGISTER_TEMPLATE_3_1(extern, ElementWiseProduct, MemoryBuffer, const MemoryBuffer, const MemoryBuffer, );
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(extern, SubMultiply, MemoryTile, const MemoryTile, const MemoryTile,
									const std::size_t COMMA const std::size_t COMMA const std::size_t COMMA const MatrixOperation COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(extern, BatchedMultiply, MemoryCube, const MemoryCube, const MemoryCube,
									const std::size_t COMMA const std::size_t COMMA const MatrixOperation COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(extern, Dot, MemoryBuffer, const MemoryTile, const MemoryBuffer, const MatrixOperation);
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(extern, BatchedDot, MemoryTile, const MemoryCube, const MemoryTile, const std::size_t COMMA const std::size_t COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_1_FP_ONLY(extern, KroneckerProduct, MemoryTile, const MemoryBuffer, const MemoryBuffer, );
	REGISTER_TEMPLATE_RET_1_FP_ONLY(extern, ArgAbsMin, int&, const MemoryBuffer, );
	REGISTER_TEMPLATE_RET_1_FP_ONLY(extern, ColumnWiseArgAbsMin, buffer::MemoryBuffer<Provider::cuBlas COMMA MathDomain::Int>&, const MemoryTile, );
	REGISTER_TEMPLATE_RET_1_FP_ONLY(extern, ArgAbsMax, int&, const MemoryBuffer, );
	REGISTER_TEMPLATE_RET_1_FP_ONLY(extern, ColumnWiseArgAbsMax, buffer::MemoryBuffer<Provider::cuBlas COMMA MathDomain::Int>&, const MemoryTile, );
	REGISTER_TEMPLATE_RETX_1_FP_ONLY(extern, EuclideanNorm, const MemoryBuffer, );
	REGISTER_TEMPLATE_FP_ONLY(extern, LuFactorization, MemoryTile, COMMA MemoryBuffer<MathDomain::Int>&);
	REGISTER_TEMPLATE_2_FP_ONLY(extern, LuSolve, const MemoryTile, MemoryTile, COMMA const MemoryBuffer<MathDomain::Int>& COMMA MatrixOperation);
	REGISTER_TEMPLATE_3_FP_ONLY(extern, QrFactorization, MemoryTile, MemoryBuffer, MemoryBuffer, );
	REGISTER_TEMPLATE_4_FP_ONLY(extern, QrSolve, const MemoryTile, MemoryTile, const MemoryBuffer, MemoryBuffer, COMMA MatrixOperation);
	REGISTER_TEMPLATE_FP_ONLY(extern, AllocateCsrHandle, SparseMemoryTile, );
	REGISTER_TEMPLATE_FP_ONLY(extern, FreeCsrHandle, SparseMemoryTile, );
	REGISTER_TEMPLATE_2_1_FP_ONLY(extern, SparseAddEqual, MemoryBuffer, const SparseMemoryBuffer, );
	REGISTER_TEMPLATE_4_X_2_FP_ONLY(extern, SparseDot, MemoryBuffer, const SparseMemoryTile, const MemoryBuffer, MemoryBuffer, COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(extern, BatchedSparseDot, MemoryTile, const SparseMemoryCube, const MemoryTile,
									const std::size_t COMMA const std::size_t COMMA const std::size_t COMMA const MatrixOperation);
	REGISTER_TEMPLATE_4_X_2_FP_ONLY(extern, SparseMultiply, MemoryTile, const SparseMemoryTile, const MemoryTile, MemoryBuffer, COMMA const bool COMMA const MatrixOperation);
	REGISTER_TEMPLATE_4_X_2_FP_ONLY(extern, BatchedSparseMultiply, MemoryCube, const SparseMemoryCube, const MemoryCube, MemoryBuffer,
									COMMA const bool COMMA const std::size_t COMMA const std::size_t COMMA const std::size_t COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_FP_ONLY(extern, SparseQrSolve, const SparseMemoryTile, const MemoryTile, MemoryTile, );
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(extern, Dot, MemoryBuffer, const TridiagonalMemoryBuffer, const MemoryBuffer, const MatrixOperation);
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(extern, Multiply, MemoryTile, const TridiagonalMemoryBuffer, const MemoryTile, const MatrixOperation);
	REGISTER_TEMPLATE_4_FP_ONLY(extern, ThomasAlgorithm, MemoryTile, const TridiagonalMemoryBuffer, const MemoryTile, MemoryBuffer, COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_FP_ONLY(extern, LuSolve, MemoryTile, const TridiagonalMemoryBuffer, MemoryBuffer, COMMA const MatrixOperation);
	REGISTER_TEMPLATE_2_FP_ONLY(extern, Transpose, MemoryTile, const MemoryTile, );
	REGISTER_TEMPLATE_3_FP_ONLY(extern, BatchedTridiagonalSolver, MemoryTile, TridiagonalMemoryTile, MemoryBuffer, COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_FP_ONLY(extern, InterleavedThomasAlgorithm, MemoryTile, TridiagonalMemoryTile, MemoryBuffer, COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_1_FP_ONLY(extern, BatchedTransposedKroneckerProduct, MemoryCube, const MemoryTile, const MemoryTile, );
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<MathDomain DomainT>
	using MemoryBuffer = buffer::MemoryBuffer<Provider::cuBlas, DomainT>;

	template<MathDomain DomainT>
	using MemoryTile = buffer::MemoryTile<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using MemoryCube = buffer::MemoryCube<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using SparseMemoryBuffer = buffer::SparseMemoryBuffer<ProviderT, DomainT>;

	template<MathDomain DomainT>
	using SparseMemoryTile = buffer::SparseMemoryTile<ProviderT, DomainT>;

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Add(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool AddEqual(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool AddEqualMatrix(MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MatrixOperation, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
											 const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Scale(MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool ScaleColumns(MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool ElementWiseProduct(MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool SubMultiply(MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const MemoryTile<DomainT>&, const std::size_t, const std::size_t, const std::size_t, const MatrixOperation,
										  const MatrixOperation, const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool BatchedMultiply(MemoryCube<DomainT>&, const MemoryCube<DomainT>&, const MemoryCube<DomainT>&, const std::size_t, const std::size_t, const MatrixOperation,
											  const MatrixOperation, const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool Dot(MemoryBuffer<DomainT>&, const MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
								  const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool BatchedDot(MemoryTile<DomainT>&, const MemoryCube<DomainT>&, const MemoryTile<DomainT>&, const std::size_t, const std::size_t, const MatrixOperation,
										 const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool KroneckerProduct(MemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, const MemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool ArgAbsMin(int&, const MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool ColumnWiseArgAbsMin(buffer::MemoryBuffer<ProviderT, MathDomain::Int>&, const MemoryTile<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool ArgAbsMax(int&, const MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool ColumnWiseArgAbsMax(buffer::MemoryBuffer<ProviderT, MathDomain::Int>&, const MemoryTile<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool EuclideanNorm(typename DomainTraits<DomainT>::Type&, const MemoryBuffer<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	// Dense Solvers
	template<MathDomain DomainT>
	[[nodiscard]] inline bool LuFactorization(MemoryTile<DomainT>&, MemoryBuffer<MathDomain::Int>&) noexcept
	{
		assert(false);
		return false;
	}
	template<MathDomain DomainT>
	[[nodiscard]] inline bool LuSolve(const MemoryTile<DomainT>&, MemoryTile<DomainT>&, const MemoryBuffer<MathDomain::Int>&, MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}
	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool QrFactorization(buffer::MemoryTile<ProviderT, DomainT>&, buffer::MemoryBuffer<ProviderT, DomainT>&) noexcept
	{
		assert(false);
		return false;
	}
	template<Provider ProviderT, MathDomain DomainT>
	[[nodiscard]] inline bool QrSolve(const buffer::MemoryTile<ProviderT, DomainT>&, buffer::MemoryTile<ProviderT, DomainT>&, const buffer::MemoryBuffer<ProviderT, DomainT>&,
									  const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}

	// Sparse Blas
	template<MathDomain DomainT>
	[[nodiscard]] bool AllocateCsrHandle(SparseMemoryTile<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool FreeCsrHandle(SparseMemoryTile<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool SparseAddEqual(MemoryBuffer<DomainT>&, const SparseMemoryBuffer<DomainT>&, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool SparseDot(MemoryBuffer<DomainT>&, const SparseMemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, buffer::MemoryBuffer<ProviderT, DomainT>&, const MatrixOperation,
										const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}
	template<MathDomain DomainT>
	[[nodiscard]] inline bool BatchedSparseDot(MemoryBuffer<DomainT>&, const SparseMemoryTile<DomainT>&, const MemoryBuffer<DomainT>&, buffer::MemoryBuffer<ProviderT, DomainT>&, const MatrixOperation,
											   const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] inline bool SparseMultiply(MemoryTile<DomainT>&, const SparseMemoryTile<DomainT>&, const MemoryTile<DomainT>&, buffer::MemoryBuffer<ProviderT, DomainT>&, const bool,
											 const MatrixOperation, const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}
	template<MathDomain DomainT>
	[[nodiscard]] inline bool BatchedSparseMultiply(MemoryTile<DomainT>&, const SparseMemoryTile<DomainT>&, const MemoryTile<DomainT>&, buffer::MemoryBuffer<ProviderT, DomainT>&, const bool,
													const std::size_t, const std::size_t, const std::size_t, const MatrixOperation, const typename DomainTraits<DomainT>::Type,
													const typename DomainTraits<DomainT>::Type) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool SparseQrSolve(const SparseMemoryTile<DomainT>&, const MemoryTile<DomainT>&, MemoryTile<DomainT>&)
	{
		assert(false);
		return false;
	}

	// Tridiagonal BLAS
	template<MathDomain DomainT>
	[[nodiscard]] bool Dot(MemoryBuffer<DomainT>&, const buffer::TridiagonalMemoryTile<ProviderT, DomainT>&, const MemoryBuffer<DomainT>&, const MatrixOperation,
						   const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Multiply(MemoryTile<DomainT>&, const buffer::TridiagonalMemoryTile<ProviderT, DomainT>&, const MemoryTile<DomainT>&, const MatrixOperation,
								const typename DomainTraits<DomainT>::Type, const typename DomainTraits<DomainT>::Type)
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool ThomasAlgorithm(buffer::MemoryTile<ProviderT, DomainT>&, const buffer::TridiagonalMemoryTile<ProviderT, DomainT>&, const buffer::MemoryTile<ProviderT, DomainT>&,
									   buffer::MemoryBuffer<ProviderT, DomainT>&, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool LuSolve(buffer::MemoryTile<ProviderT, DomainT>&, const buffer::TridiagonalMemoryTile<ProviderT, DomainT>&, const buffer::MemoryTile<ProviderT, DomainT>&,
							   buffer::MemoryBuffer<ProviderT, DomainT>&, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Transpose(MemoryTile<DomainT>&, const MemoryTile<DomainT>&) noexcept
	{
		assert(false);
		return false;
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedTridiagonalSolver(MemoryTile<DomainT>&, buffer::TridiagonalMemoryTile<ProviderT, DomainT>&, MemoryBuffer<DomainT>&, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}
	template<MathDomain DomainT>
	[[nodiscard]] bool InterleavedThomasAlgorithm(MemoryTile<DomainT>&, buffer::TridiagonalMemoryTile<ProviderT, DomainT>&, MemoryBuffer<DomainT>&, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
