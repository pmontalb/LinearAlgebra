#pragma once

#include "Sparse/Matrix/SparseMatrixView.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace la
{
	template<typename T>
	struct SparseKeyValueTriple
	{
		std::size_t rowIndex = 0;
		std::size_t colIndex = 0;
		T value = T(0);
		constexpr SparseKeyValueTriple() noexcept = default;
		constexpr SparseKeyValueTriple(const std::size_t rowIndex_, const std::size_t colIndex_, const T value_) noexcept
			: rowIndex(rowIndex_), colIndex(colIndex_), value(value_)
		{
		}

		[[nodiscard]] constexpr bool operator<(const SparseKeyValueTriple& rhs) const noexcept
		{
			if (rowIndex != rhs.rowIndex)
				return rowIndex < rhs.rowIndex;
			return colIndex < rhs.colIndex;
		}
	};

	template<typename T, Provider ProviderT, SparseFormat FormatT>
	class SparseMatrix: public SparseMatrixBase<SparseMatrix<T, ProviderT, FormatT>, T, ProviderT, FormatT>
	{
		static_assert(!std::is_const_v<T>, "Owning la::SparseMatrix<T, ...> must use a non-const T; use la::SparseMatrixView<const T, ...> for read-only views");

	public:
		using SparseMatrixBaseType = SparseMatrixBase<SparseMatrix<T, ProviderT, FormatT>, T, ProviderT, FormatT>;
		using ScalarType = typename SparseMatrixBaseType::ScalarType;
		static constexpr MathDomain Domain = SparseMatrixBaseType::Domain;
		static constexpr SparseFormat Format = FormatT;
		static constexpr bool IsView = false;

		using SparseKeyValueTriple = la::SparseKeyValueTriple<T>;

		// constructors
		constexpr SparseMatrix() noexcept = default;

		// Sorts and merges duplicate (row, col) entries automatically if needed
		explicit SparseMatrix(const std::vector<SparseKeyValueTriple>& keyValueTriples, const std::size_t nRows, const std::size_t nCols) noexcept;
		explicit SparseMatrix(const std::vector<T>& values, const std::vector<int>& innerIndices, const std::vector<int>& outerPointers, const std::size_t nRows,
							  const std::size_t nCols) noexcept;
		explicit SparseMatrix(const SparseMatrixView<const T, ProviderT, FormatT>& rhs) noexcept;
		SparseMatrix(const SparseMatrix& rhs) noexcept;
		SparseMatrix(SparseMatrix&& rhs) noexcept;
		SparseMatrix& operator=(const SparseMatrix& rhs) noexcept;
		SparseMatrix& operator=(SparseMatrix&& rhs) noexcept;
		~SparseMatrix() noexcept;

		// initializers
		SparseMatrix& MakeIdentity() noexcept;

		void FromBinaryFile(const std::filesystem::path& file) noexcept;

	private:
		friend SparseMatrixBaseType;

		void Release() noexcept;
		void AllocateAndCopyFrom(const SparseMatrixView<const T, ProviderT, FormatT>& rhs) noexcept;
		void AllocateHandleIfSupported() noexcept;
		void FreeHandleIfAllocated() noexcept;

		[[nodiscard]] constexpr std::size_t RowsImpl() const noexcept { return _nRows; }
		[[nodiscard]] constexpr std::size_t ColsImpl() const noexcept { return _nCols; }
		[[nodiscard]] constexpr std::size_t NonZeroesImpl() const noexcept { return _nnz; }
		[[nodiscard]] constexpr const T* ValuesDataImpl() const noexcept { return _values; }
		[[nodiscard]] constexpr T* ValuesDataImpl() noexcept { return _values; }
		[[nodiscard]] constexpr const int* InnerIndicesDataImpl() const noexcept { return _innerIndices; }
		[[nodiscard]] constexpr const int* OuterPointersDataImpl() const noexcept { return _outerPointers; }
		[[nodiscard]] constexpr std::uintptr_t ThirdPartyHandleImpl() const noexcept { return _thirdPartyHandle; }

		std::size_t _nRows = 0;
		std::size_t _nCols = 0;
		std::size_t _nnz = 0;
		T* _values = nullptr;
		int* _innerIndices = nullptr;
		int* _outerPointers = nullptr;
		std::uintptr_t _thirdPartyHandle = 0x0;
	};

	// static API
	template<typename OStream, SparseMatrixExpression MatT>
	OStream& operator<<(OStream& os, const MatT& m);

	template<typename T, Provider ProviderT, SparseFormat FormatT = SparseFormat::CSR>
	[[nodiscard]] SparseMatrix<T, ProviderT, FormatT> SparseEye(const std::size_t nRows) noexcept;

	template<SparseMatrixExpression MatT>
	[[nodiscard]] Vector<typename std::remove_cvref_t<MatT>::ScalarType, std::remove_cvref_t<MatT>::ProviderValue> operator*(
		const MatT& lhs,
		const std::type_identity_t<VectorView<const typename std::remove_cvref_t<MatT>::ScalarType, std::remove_cvref_t<MatT>::ProviderValue>>& rhs) noexcept;

	template<SparseMatrixExpression MatT>
	[[nodiscard]] Matrix<typename std::remove_cvref_t<MatT>::ScalarType, std::remove_cvref_t<MatT>::ProviderValue> operator*(
		const MatT& lhs,
		const std::type_identity_t<MatrixView<const typename std::remove_cvref_t<MatT>::ScalarType, std::remove_cvref_t<MatT>::ProviderValue>>& rhs) noexcept;

	template<SparseMatrixExpression LhsMatT, SparseMatrixExpression RhsMatT>
		requires (std::same_as<typename std::remove_cvref_t<LhsMatT>::ScalarType, typename std::remove_cvref_t<RhsMatT>::ScalarType> &&
				  std::remove_cvref_t<LhsMatT>::ProviderValue == std::remove_cvref_t<RhsMatT>::ProviderValue && OnHost<std::remove_cvref_t<LhsMatT>::ProviderValue>())
	[[nodiscard]] SparseMatrix<typename std::remove_cvref_t<LhsMatT>::ScalarType, std::remove_cvref_t<LhsMatT>::ProviderValue, SparseFormat::CSR> operator*(const LhsMatT& lhs,
																																							 const RhsMatT& rhs) noexcept;

	template<SparseMatrixExpression LhsMatT, SparseMatrixExpression RhsMatT>
	[[nodiscard]] SparseMatrix<typename std::remove_cvref_t<LhsMatT>::ScalarType, std::remove_cvref_t<LhsMatT>::ProviderValue, std::remove_cvref_t<LhsMatT>::Format> operator+(
		const LhsMatT& lhs, const RhsMatT& rhs) noexcept;
}	 // namespace la

#include "Sparse/Matrix/SparseMatrixBase.tpp"
#include "Sparse/Matrix/SparseMatrix.tpp"
