
#pragma once

#include "Impl/Buffer.h"
#include "Vector.h"
#include "Matrix.h"

#include "Buffers/SparseMemoryTile.h"

namespace la
{
	template<typename T, Provider ProviderT>
	class SparseMatrix: public detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>
	{
		using Base = detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>;
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

	public:
		struct SparseKeyValueTriple
		{
			std::size_t rowIndex;
			std::size_t colIndex;
			T value;
			SparseKeyValueTriple(const std::size_t rowIndex_, const std::size_t colIndex_, const T value_) noexcept : rowIndex(rowIndex_), colIndex(colIndex_), value(value_) {}

			bool operator<(const SparseKeyValueTriple& rhs) const noexcept
			{
				if (rowIndex != rhs.rowIndex)
					return rowIndex < rhs.rowIndex;
				return colIndex < rhs.colIndex;
			}
		};

		// constructors
		SparseMatrix() = default;

		// NB: assumes the vector is sorted (entries are sorted by row) and contains no duplicates
		explicit SparseMatrix(std::vector<SparseKeyValueTriple>& keyValuePairs, const std::size_t nRows, const std::size_t nCols) noexcept;
		SparseMatrix(const SparseMatrix& rhs) noexcept;
		SparseMatrix(SparseMatrix&& rhs) noexcept;
		SparseMatrix& operator=(const SparseMatrix& rhs) noexcept;
		SparseMatrix& operator=(SparseMatrix&& rhs) noexcept;
		SparseMatrix(const la::buffer::SparseMemoryTile<ProviderT, Domain>& nonOwningBuffer) noexcept;
		~SparseMatrix() noexcept;

		// initializers
		SparseMatrix& MakeIdentity() noexcept;

		// returns the dense equivalent
		[[nodiscard]] std::vector<T> Get() const noexcept;

		[[nodiscard]] Matrix<T, ProviderT> AsDense() const noexcept;

		// Utilities
		[[nodiscard]] constexpr auto Rows() const noexcept { return _buffer.nRows; }
		[[nodiscard]] constexpr auto Cols() const noexcept { return _buffer.nCols; }
		[[nodiscard]] constexpr auto Size() const noexcept { return _buffer.nRows * _buffer.nCols; }
		[[nodiscard]] constexpr auto Empty() const noexcept { return Size() == 0; }
		[[nodiscard]] constexpr auto NonZeroes() const noexcept { return _buffer.size; }
		[[nodiscard]] constexpr const auto& GetBuffer() const noexcept { return _buffer; }
		[[nodiscard]] constexpr auto& GetBuffer() noexcept { return _buffer; }

		// BLAS
		[[nodiscard]] Vector<T, ProviderT> Dot(const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1), const T beta = T(0)) const noexcept;
		void Dot(Vector<T, ProviderT>& out, const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1), const T beta = T(0)) const noexcept;
		void Dot(Vector<T, ProviderT>& out, const Vector<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1), const T beta = T(0)) const noexcept;
		// WARNING: the functions below require the same sparsity pattern
		[[nodiscard]] SparseMatrix Add(const SparseMatrix& rhs, const T alpha = T(1)) noexcept;
		SparseMatrix& AddEqual(const SparseMatrix& rhs, const T alpha = T(1)) noexcept;
		SparseMatrix& Scale(const T alpha) noexcept;

		[[nodiscard]] Matrix<T, ProviderT> Multiply(const Matrix<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
									  const T beta = T(0)) const noexcept;
		void Multiply(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
					  const T beta = T(0)) const noexcept;

		[[nodiscard]] Matrix<T, ProviderT> Multiply(const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
													const T beta = T(0)) const noexcept;
		void Multiply(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
					  const T beta = T(0)) const noexcept;

		[[nodiscard]] Matrix<T, ProviderT> Multiply(const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
													const T beta = T(0)) const noexcept;
		void Multiply(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
					  const T beta = T(0)) const noexcept;

	private:
		la::buffer::SparseMemoryTile<ProviderT, Domain> _buffer { 0x0, 0, 0x0, 0x0, 0, 0, 0 };
	};

	// static API
	template<typename OStream, typename T, Provider ProviderT>
	[[nodiscard]] OStream& operator<<(OStream& os, const SparseMatrix<T, ProviderT>& m);
	template<typename T, Provider ProviderT>
	[[nodiscard]] constexpr SparseMatrix<T, ProviderT> SparseEye(const std::size_t nRows) noexcept;
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator*(const SparseMatrix<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> operator*(const SparseMatrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT> operator+(const SparseMatrix<T, ProviderT>& lhs, const SparseMatrix<T, ProviderT>& rhs) noexcept;
}	 // namespace la

#include "Impl/SparseMatrix.tpp"
