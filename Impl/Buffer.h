
#pragma once

#include "Enums/MathDomain.h"
#include "Enums/Provider.h"

#include "Buffers/MemoryBuffer.h"

#include "Routines/Blas.h"
#include "Routines/Extensions.h"
#include "Routines/Initializers.h"
#include "Routines/MemoryManager.h"
#include "Routines/Random.h"

namespace la::detail
{
	template<Provider ProviderT, MathDomain DomainT>
	class Buffer
	{
		using MemoryBuffer = buffer::MemoryBuffer<ProviderT, DomainT>;
		using MemoryTile = buffer::MemoryTile<ProviderT, DomainT>;
		using Type = typename DomainTraits<DomainT>::Type;

	public:
		explicit Buffer(const bool isOwner) noexcept : _isOwner(isOwner) {}
		Buffer(Buffer&& rhs) noexcept : _isOwner(rhs._isOwner) { rhs._isOwner = false; }

		static std::vector<Type> Get(const MemoryBuffer& buffer) noexcept
		{
			if constexpr (OnHost<ProviderT>())
			{
				assert(buffer.pointer != 0);

				const auto* pointer = buffer.GetPointer();
				std::vector<Type> ret(buffer.size);
				std::copy(pointer, pointer + buffer.size, ret.begin());
				return ret;
			}
			else
			{
				// TODO
			}
		}

		// initializers
		static constexpr void CopyFrom(MemoryBuffer& buffer, const MemoryBuffer& rhs) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Copy(buffer, rhs);
			else
			{
				// TODO
			}
		}
		static constexpr void CopyFrom(MemoryBuffer& buffer, const std::vector<Type>& rhs) noexcept
		{
			// NOLINTNEXTLINE
			MemoryBuffer rhsBuf = { reinterpret_cast<std::uintptr_t>(rhs.data()), rhs.size() };
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Copy(buffer, rhsBuf);
			else
			{
				// TODO
			}
		}
		static constexpr void Fill(MemoryBuffer& buffer, const Type value) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Fill(buffer, value);
			else
			{
				// TODO
			}
		}
		static constexpr void Reciprocal(MemoryBuffer& buffer) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Reciprocal(buffer);
			else
			{
				// TODO
			}
		}
		static constexpr void LinSpace(MemoryBuffer& buffer, const Type x0, const Type x1) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::LinSpace(buffer, x0, x1);
			else
			{
				// TODO
			}
		}

		// random
		static void RandomUniform(MemoryBuffer& buffer, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandUniform(buffer, seed);
			else
			{
				// TODO
			}
		}
		static void RandomGaussian(MemoryBuffer& buffer, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandNormal(buffer, seed);
			else
			{
				// TODO
			}
		}
		static void RandomShuffle(MemoryBuffer& buffer, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandShuffle(buffer, seed);
			else
			{
				// TODO
			}
		}
		static void RandomShufflePair(MemoryBuffer& buf1, MemoryBuffer& buf2, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandShufflePair(buf1, buf2, seed);
			else
			{
				// TODO
			}
		}
		static void RandomShuffleColumns(MemoryTile& buffer, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandShuffleColumns(buffer, seed);
			else
			{
				// TODO
			}
		}
		static void RandomShuffleColumnsPair(MemoryTile& buffer, MemoryTile& other, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RandShuffleColumnsPair(buffer, other, seed);
			else
			{
				// TODO
			}
		}

		// BLAS
		static void AddEqual(MemoryBuffer& lhs, const MemoryBuffer& rhs, const Type alpha = Type(1)) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::AddEqual(lhs, rhs, alpha);
			else
			{
				// TODO
			}
		}
		static void Scale(MemoryBuffer& buffer, const Type alpha) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Scale(buffer, alpha);
			else
			{
				// TODO
			}
		}
		static void ElementWiseProduct(MemoryBuffer& res, const MemoryBuffer& lhs, const MemoryBuffer& rhs, const Type alpha = Type(1)) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ElementWiseProduct(res, lhs, rhs, alpha);
			else
			{
				// TODO
			}
		}
		[[nodiscard]] static Type EuclideanNorm(const MemoryBuffer& buffer) noexcept
		{
			Type norm;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::EuclideanNorm(norm, buffer);
			else
			{
				// TODO
			}
			return norm;
		}

		static void Eye(MemoryTile& res) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Eye(res);
			else
			{
				// TODO
			}
		}
		static void AddEqual(MemoryTile& lhs, const MemoryTile& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None, const Type alpha = Type(1), const Type beta = Type(1)) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::AddEqualMatrix(lhs, rhs, lhsOperation, rhsOperation, alpha, beta);
			else
			{
				// TODO
			}
		}

		static void Dot(MemoryBuffer& out, const MemoryTile& lhs, const MemoryBuffer& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const Type alpha = Type(1), const Type beta = Type(1)) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Dot(out, lhs, rhs, lhsOperation, alpha, beta);
			else
			{
				// TODO
			}
		}

		static void KroneckerProduct(MemoryTile& A, const MemoryBuffer& x, const MemoryBuffer& y, const Type alpha = Type(1)) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::KroneckerProduct(A, x, y, alpha);
			else
			{
				// TODO
			}
		}

		static void RowWiseSum(MemoryBuffer& x, const MemoryTile& A, MemoryBuffer& cache, const MatrixOperation aOperation = MatrixOperation::None) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::RowWiseSum(x, A, cache, aOperation);
			else
			{
				// TODO
			}
		}

		static void ScaleColumns(MemoryTile& z, const MemoryBuffer& alpha) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ScaleColumns(z, alpha);
			else
			{
				// TODO
			}
		}

		static void SubMultiply(MemoryTile& A, const MemoryTile& B, const MemoryTile& C, const std::size_t nRowsB,
								const std::size_t nColsB, const std::size_t nColsC, const MatrixOperation opB = MatrixOperation::None, const MatrixOperation opC = MatrixOperation::None, const Type alpha = Type(1),
								const Type beta = Type(0))
		{
			static_assert(OnHost<ProviderT>());

			if constexpr (OnHost<ProviderT>())
				la::routines::host::SubMultiply(A, B, C, nRowsB, nColsB, nColsC, opB, opC, alpha, beta);
			else
			{
				// TODO
			}
		}

		static void Invert(MemoryTile& A, const MatrixOperation aOperation = MatrixOperation::None)
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Invert(A, aOperation);
			else
			{
				// TODO
			}
		}

		// Extra
		static int AbsoluteMinimumIndex(const MemoryBuffer& buffer) noexcept
		{
			int ret = -1;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ArgAbsMin(ret, buffer);
			else
			{
				// TODO
			}
			return ret;
		}
		static int AbsoluteMaximumIndex(const MemoryBuffer& buffer) noexcept
		{
			int ret = -1;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ArgAbsMax(ret, buffer);
			else
			{
				// TODO
			}
			return ret;
		}
		[[nodiscard]] static Type AbsoluteMinimum(const MemoryBuffer& buffer) noexcept
		{
			Type min;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::AbsMin(min, buffer);
			else
			{
				// TODO
			}

			return min;
		}
		[[nodiscard]] static Type AbsoluteMaximum(const MemoryBuffer& buffer) noexcept
		{
			Type max;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::AbsMax(max, buffer);
			else
			{
				// TODO
			}

			return max;
		}
		[[nodiscard]] static Type Minimum(const MemoryBuffer& buffer) noexcept
		{
			Type min;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Min(min, buffer);
			else
			{
				// TODO
			}
			return min;
		}
		[[nodiscard]] static Type Maximum(const MemoryBuffer& buffer) noexcept
		{
			Type max;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Max(max, buffer);
			else
			{
				// TODO
			}
			return max;
		}
		[[nodiscard]] static Type Sum(const MemoryBuffer& buffer) noexcept
		{
			Type sum;
			if constexpr (OnHost<ProviderT>())
				la::routines::host::Sum(sum, buffer);
			else
			{
				// TODO
			}
			return sum;
		}
		static void ColumnWiseArgAbsMinimum(const MemoryBuffer& out, const MemoryTile& buffer, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ColumnWiseArgAbsMin(out, buffer);
			else
			{
				// TODO
			}
		}
		static void ColumnWiseArgAbsMaximum(const MemoryBuffer& out, const MemoryTile& buffer, const unsigned seed) noexcept
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ColumnWiseArgAbsMax(out, buffer);
			else
			{
				// TODO
			}
		}

	protected:
		void Alloc(MemoryBuffer& buffer) noexcept
		{
			assert(_isOwner);
			la::routines::host::Alloc(buffer);
		}
		void Free(MemoryBuffer& buffer) noexcept
		{
			if (!_isOwner)
				return;
			la::routines::host::Free(buffer);
		}

	private:
		bool _isOwner = false;
	};
}	 // namespace la::detail
