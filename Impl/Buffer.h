
#pragma once

#include "Enums/MathDomain.h"
#include "Enums/Provider.h"

#include "Buffers/MemoryBuffer.h"
#include "Buffers/MemoryTile.h"
#include "Buffers/SparseMemoryBuffer.h"
#include "Buffers/SparseMemoryCube.h"
#include "Buffers/SparseMemoryTile.h"
#include "Buffers/TridiagonalMemoryBuffer.h"

#include "Routines/Blas.h"
#include "Routines/Extensions.h"
#include "Routines/Initializers.h"
#include "Routines/MemoryManager.h"
#include "Routines/Random.h"

#include "Kernels/Routines/Blas.h"
#include "Kernels/Routines/Extensions.h"
#include "Kernels/Routines/Initializers.h"
#include "Kernels/Routines/MemoryManager.h"
#include "Kernels/Routines/Random.h"

#include "LeakChecker.h"

namespace la
{
#if defined(LA_USE_CUDA)
	static constexpr auto defaultProvider = la::Provider::cuBlas;
#elif defined(LA_USE_MKL)
	static constexpr auto defaultProvider = la::Provider::Mkl;
#elif defined(LA_USE_OPEN_BLAS)
	static constexpr auto defaultProvider = la::Provider::OpenBlas;
#else
	#error "Didn't choose any provider"
#endif
}	 // namespace la

namespace la::detail
{
	template<Provider ProviderT, MathDomain DomainT>
	class Buffer
	{
		using MemoryBuffer = buffer::MemoryBuffer<ProviderT, DomainT>;
		using MemoryTile = buffer::MemoryTile<ProviderT, DomainT>;
		using MemoryCube = buffer::MemoryCube<ProviderT, DomainT>;

		using SparseMemoryBuffer = buffer::SparseMemoryBuffer<ProviderT, DomainT>;
		using SparseMemoryTile = buffer::SparseMemoryTile<ProviderT, DomainT>;
		using SparseMemoryCube = buffer::SparseMemoryCube<ProviderT, DomainT>;
		using TridiagonalMemoryTile = buffer::TridiagonalMemoryBuffer<ProviderT, DomainT>;

		using Type = typename DomainTraits<DomainT>::Type;

	public:
		Buffer() = default;
		explicit Buffer(const bool isOwner) noexcept : _isOwner(isOwner) {}
		Buffer(Buffer&& rhs) noexcept : _isOwner(rhs._isOwner) { rhs._isOwner = false; }

	protected:
		Buffer& operator=(Buffer&& rhs) noexcept
		{
			_isOwner = rhs._isOwner;
			rhs._isOwner = false;
			return *this;
		}

	public:
		static std::vector<Type> Get(const MemoryBuffer& buffer) noexcept
		{
			assert(buffer.pointer != 0);
			std::vector<Type> ret(buffer.size);

			if constexpr (OnHost<ProviderT>())
			{
				const auto* pointer = buffer.GetPointer();
				std::copy(pointer, pointer + buffer.size, ret.begin());
			}
			else
			{
				MemoryBuffer hostBuffer { reinterpret_cast<std::uintptr_t>(ret.data()), ret.size() };
				la::routines::device::Copy(hostBuffer, buffer);
			}

			return ret;
		}

		constexpr bool IsOwner() const noexcept { return _isOwner; }

		// initializers
		template<MathDomain T>
		static constexpr void CopyFrom(buffer::MemoryBuffer<ProviderT, T>& buffer, const buffer::MemoryBuffer<ProviderT, T>& rhs) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Copy(buffer, rhs);
			else
				la::routines::device::Copy(buffer, rhs);
		}
		static constexpr void CopyFrom(MemoryBuffer& buffer, const std::vector<Type>& rhs) noexcept
		{
			// NOLINTNEXTLINE
			MemoryBuffer rhsBuf = { reinterpret_cast<std::uintptr_t>(rhs.data()), rhs.size() };
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Copy(buffer, rhsBuf);
			else
				la::routines::device::Copy(buffer, rhsBuf);
		}
		static constexpr void Fill(MemoryBuffer& buffer, const Type value) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Fill(buffer, value);
			else
				la::routines::device::Fill(buffer, value);
		}
		static constexpr void Reciprocal(MemoryBuffer& buffer) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Reciprocal(buffer);
			else
				la::routines::device::Reciprocal(buffer);
		}
		static constexpr void LinSpace(MemoryBuffer& buffer, const Type x0, const Type x1) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::LinSpace(buffer, x0, x1);
			else
				la::routines::device::LinSpace(buffer, x0, x1);
		}

		// random
		static void RandomUniform(MemoryBuffer& buffer, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandUniform(buffer, seed);
			else
				la::routines::device::RandUniform(buffer, seed);
		}
		static void RandomGaussian(MemoryBuffer& buffer, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandNormal(buffer, seed);
			else
				la::routines::device::RandNormal(buffer, seed);
		}
		static void RandomShuffle(MemoryBuffer& buffer, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandShuffle(buffer, seed);
			else
				la::routines::device::RandShuffle(buffer, seed);
		}
		static void RandomShufflePair(MemoryBuffer& buf1, MemoryBuffer& buf2, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandShufflePair(buf1, buf2, seed);
			else
				la::routines::device::RandShufflePair(buf1, buf2, seed);
		}
		static void RandomShuffleColumns(MemoryTile& buffer, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandShuffleColumns(buffer, seed);
			else
				la::routines::device::RandShuffleColumns(buffer, seed);
		}
		static void RandomShuffleColumnsPair(MemoryTile& buffer, MemoryTile& other, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandShuffleColumnsPair(buffer, other, seed);
			else
				la::routines::device::RandShuffleColumnsPair(buffer, other, seed);
		}

		// BLAS
		static void AddEqual(MemoryBuffer& lhs, const MemoryBuffer& rhs, const Type alpha) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::AddEqual(lhs, rhs, alpha);
			else
				la::routines::device::AddEqual(lhs, rhs, alpha);
		}
		static void Scale(MemoryBuffer& buffer, const Type alpha) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Scale(buffer, alpha);
			else
				la::routines::device::Scale(buffer, alpha);
		}
		static void ElementWiseProduct(MemoryBuffer& res, const MemoryBuffer& lhs, const MemoryBuffer& rhs, const Type alpha) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ElementWiseProduct(res, lhs, rhs, alpha);
			else
				la::routines::device::ElementWiseProduct(res, lhs, rhs, alpha);
		}
		[[nodiscard]] static Type EuclideanNorm(const MemoryBuffer& buffer) noexcept
		{
			Type norm;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::EuclideanNorm(norm, buffer);
			else
				la::routines::device::EuclideanNorm(norm, buffer);

			return norm;
		}

		static void Eye(MemoryTile& res) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Eye(res);
			else
				la::routines::device::Eye(res);
		}
		static void AddEqual(MemoryTile& lhs, const MemoryTile& rhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const Type alpha, const Type beta) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::AddEqualMatrix(lhs, rhs, lhsOperation, rhsOperation, alpha, beta);
			else
				la::routines::device::AddEqualMatrix(lhs, rhs, lhsOperation, rhsOperation, alpha, beta);
		}

		static void Dot(MemoryBuffer& out, const MemoryTile& lhs, const MemoryBuffer& rhs, const MatrixOperation lhsOperation, const Type alpha, const Type beta) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Dot(out, lhs, rhs, lhsOperation, alpha, beta);
			else
				la::routines::device::Dot(out, lhs, rhs, lhsOperation, alpha, beta);
		}
		static void BatchedDot(MemoryTile& A, const MemoryCube& B, const MemoryTile& C, const std::size_t strideB, const std::size_t strideC, const MatrixOperation opB,
							   const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::BatchedDot(A, B, C, strideB, strideC, opB, alpha, beta);
			else
				la::routines::device::BatchedDot(A, B, C, strideB, strideC, opB, alpha, beta);
		}
		static void BatchedDot(MemoryCube& A, const MemoryCube& B, const MemoryCube& C, const std::size_t strideB, const std::size_t strideC, const MatrixOperation opB,
							   const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::BatchedDot(A, B, C, strideB, strideC, opB, alpha, beta);
			else
				la::routines::device::BatchedDot(A, B, C, strideB, strideC, opB, alpha, beta);
		}
		static void KroneckerProduct(MemoryTile& A, const MemoryBuffer& x, const MemoryBuffer& y, const Type alpha) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::KroneckerProduct(A, x, y, alpha);
			else
				la::routines::device::KroneckerProduct(A, x, y, alpha);
		}
		static void BatchedTransposedKroneckerProduct(MemoryCube& A, const MemoryTile& x, const MemoryTile& y, const Type alpha) noexcept
		{
			assert(x.nCols == A.nCubes);
			assert(y.nCols == A.nCubes);
			assert(x.nRows == A.nRows);
			assert(y.nRows == A.nCols);
			if constexpr (OnHost<ProviderT>())
			{
				for (std::size_t k = 0; k < A.nCubes; ++k)
				{
					auto tmp = buffer::ExtractMatrixBufferFromCube(A, k);
					KroneckerProduct(tmp, buffer::ExtractColumnBufferFromMatrix(x, k), buffer::ExtractColumnBufferFromMatrix(y, k), alpha);
				}
				//				la::routines::host::BatchedTransposedKroneckerProduct(A, x, y, alpha);
			}
			else
				la::routines::device::BatchedTransposedKroneckerProduct(A, x, y, alpha);
		}

		static void RowWiseSum(MemoryBuffer& x, const MemoryTile& A, MemoryBuffer& cache, const MatrixOperation aOperation) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RowWiseSum(x, A, cache, aOperation);
			else
				la::routines::device::RowWiseSum(x, A, cache, aOperation);
		}

		static void ScaleColumns(MemoryTile& z, const MemoryBuffer& alpha) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ScaleColumns(z, alpha);
			else
				la::routines::device::ScaleColumns(z, alpha);
		}

		static void SubMultiply(MemoryTile& A, const MemoryTile& B, const MemoryTile& C, const std::size_t nRowsB, const std::size_t nColsB, const std::size_t nColsC, const MatrixOperation opB,
								const MatrixOperation opC, const Type alpha, const Type beta)
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::SubMultiply(A, B, C, nRowsB, nColsB, nColsC, opB, opC, alpha, beta);
			else
				la::routines::device::SubMultiply(A, B, C, nRowsB, nColsB, nColsC, opB, opC, alpha, beta);
		}

		static void BatchedMultiply(MemoryCube& A, const MemoryCube& B, const MemoryCube& C, const std::size_t strideB, const std::size_t strideC, const MatrixOperation opB, const MatrixOperation opC,
									const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::BatchedMultiply(A, B, C, strideB, strideC, opB, opC, alpha, beta);
			else
				la::routines::device::BatchedMultiply(A, B, C, strideB, strideC, opB, opC, alpha, beta);
		}

		// Extra
		static int AbsoluteMinimumIndex(const MemoryBuffer& buffer) noexcept
		{
			int ret = -1;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ArgAbsMin(ret, buffer);
			else
				la::routines::device::ArgAbsMin(ret, buffer);
			return ret;
		}
		static int AbsoluteMaximumIndex(const MemoryBuffer& buffer) noexcept
		{
			int ret = -1;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ArgAbsMax(ret, buffer);
			else
				la::routines::device::ArgAbsMax(ret, buffer);
			return ret;
		}
		[[nodiscard]] static Type AbsoluteMinimum(const MemoryBuffer& buffer) noexcept
		{
			Type min;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::AbsMin(min, buffer);
			else
				la::routines::device::AbsMin(min, buffer);

			return min;
		}
		[[nodiscard]] static Type AbsoluteMaximum(const MemoryBuffer& buffer) noexcept
		{
			Type max;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::AbsMax(max, buffer);
			else
				la::routines::device::AbsMax(max, buffer);

			return max;
		}
		[[nodiscard]] static Type Minimum(const MemoryBuffer& buffer) noexcept
		{
			Type min;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Min(min, buffer);
			else
				la::routines::device::Min(min, buffer);
			return min;
		}
		[[nodiscard]] static Type Maximum(const MemoryBuffer& buffer) noexcept
		{
			Type max;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Max(max, buffer);
			else
				la::routines::device::Max(max, buffer);
			return max;
		}
		[[nodiscard]] static Type Sum(const MemoryBuffer& buffer) noexcept
		{
			Type sum;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Sum(sum, buffer);
			else
				la::routines::device::Sum(sum, buffer);
			return sum;
		}
		static void ColumnWiseArgAbsMinimum(buffer::MemoryBuffer<ProviderT, MathDomain::Int>& out, const MemoryTile& buffer) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ColumnWiseArgAbsMin(out, buffer);
			else
				la::routines::device::ColumnWiseArgAbsMin(out, buffer);
		}
		static void ColumnWiseArgAbsMaximum(buffer::MemoryBuffer<ProviderT, MathDomain::Int>& out, const MemoryTile& buffer) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ColumnWiseArgAbsMax(out, buffer);
			else
				la::routines::device::ColumnWiseArgAbsMax(out, buffer);
		}

		// Sparse BLAS
		static void AddEqual(MemoryBuffer& lhs, const SparseMemoryBuffer& rhs, const Type alpha = Type(1)) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::SparseAddEqual(lhs, rhs, alpha);
			else
				la::routines::device::SparseAddEqual(lhs, rhs, alpha);
		}
		static void AllocateCsrHandle(SparseMemoryTile& A) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::AllocateCsrHandle(A);
			else
				la::routines::device::AllocateCsrHandle(A);
		}
		static void FreeCsrHandle(SparseMemoryTile& A) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::FreeCsrHandle(A);
			else
				la::routines::device::FreeCsrHandle(A);
		}
		static void Dot(MemoryBuffer& out, const SparseMemoryTile& lhs, const MemoryBuffer& rhs, MemoryBuffer& workBuffer, const MatrixOperation lhsOperation, const Type alpha,
						const Type beta) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::SparseDot(out, lhs, rhs, lhsOperation, alpha, beta);
			else
				la::routines::device::SparseDot(out, lhs, rhs, workBuffer, lhsOperation, alpha, beta);
		}

		static void BatchedDot(MemoryTile& A, const SparseMemoryCube& B, const MemoryTile& C, const std::size_t strideRows, const std::size_t strideValues, const std::size_t strideC,
							   const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::BatchedSparseDot(A, B, C, strideRows, strideValues, strideC, opB, alpha, beta);
			else
				la::routines::device::BatchedSparseDot(A, B, C, strideRows, strideValues, strideC, opB, alpha, beta);
		}
		static void Multiply(MemoryTile& A, const SparseMemoryTile& B, const MemoryTile& C, MemoryBuffer& workBuffer, const bool preprocess, const MatrixOperation opB, const Type alpha,
							 const Type beta)
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::SparseMultiply(A, B, C, opB, alpha, beta);
			else
				la::routines::device::SparseMultiply(A, B, C, workBuffer, preprocess, opB, alpha, beta);
		}
		static void BatchedMultiply(MemoryCube& A, const SparseMemoryCube& B, const MemoryCube& C, MemoryBuffer& workBuffer, const bool preprocess, const std::size_t strideRows,
									const std::size_t strideValues, const std::size_t strideC, const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha,
									const typename DomainTraits<DomainT>::Type beta) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::BatchedSparseMultiply(A, B, C, strideRows, strideValues, strideC, opB, alpha, beta);
			else
				la::routines::device::BatchedSparseMultiply(A, B, C, workBuffer, preprocess, strideRows, strideValues, strideC, opB, alpha, beta);
		}

		// Tridiagonal BLAS
		static void Dot(MemoryBuffer& out, const TridiagonalMemoryTile& T, const MemoryBuffer& rhs, const MatrixOperation lhsOperation, const Type alpha, const Type beta) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Dot(out, T, rhs, lhsOperation, alpha, beta);
			else
				la::routines::device::Dot(out, T, rhs, lhsOperation, alpha, beta);
		}
		static void Multiply(MemoryTile& out, const TridiagonalMemoryTile& T, const MemoryTile& rhs, const MatrixOperation lhsOperation, const Type alpha, const Type beta) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Multiply(out, T, rhs, lhsOperation, alpha, beta);
			else
				la::routines::device::Multiply(out, T, rhs, lhsOperation, alpha, beta);
		}
		static void Transpose(MemoryTile& out, const MemoryTile& in) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Transpose(out, in);
			else
				la::routines::device::Transpose(out, in);
		}

	protected:
		template<MathDomain T>
		void Alloc(buffer::MemoryBuffer<ProviderT, T>& buffer) noexcept
		{
			assert(_isOwner);
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Alloc(buffer);
			else
				la::routines::device::Alloc(buffer);
		}
		template<MathDomain T>
		void Free(buffer::MemoryBuffer<ProviderT, T>& buffer) noexcept
		{
			if (!_isOwner)
				return;
			if (buffer.pointer == 0x0)
				return;

			if constexpr (OnHost<ProviderT>())
				la::routines::host::Free(buffer);
			else
				la::routines::device::Free(buffer);
		}

	private:
		bool _isOwner = true;
	};
}	 // namespace la::detail
