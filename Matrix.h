
#pragma once

#include "Impl/Buffer.h"
#include "Vector.h"

#include "Buffers/MemoryTile.h"

#include <memory>

namespace la
{
	// Column-wise
	template<typename T, Provider ProviderT>
	class Matrix: public detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>
	{
		using Base = detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>;
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

	public:
		// constructors
		Matrix(const std::size_t nRows, const std::size_t nCols) noexcept;
		Matrix(const std::size_t nRows, const std::size_t nCols, const T value) noexcept;
		Matrix(const std::size_t nRows) noexcept;
		Matrix(const Matrix& rhs) noexcept;
		Matrix(Matrix&& rhs) noexcept;
		Matrix(const std::vector<T>& rhs, const std::size_t nRows, const std::size_t nCols) noexcept;
		Matrix(const Vector<T, ProviderT>& rhs) noexcept;
		// view only, doesn't own the memory
		Matrix(const Matrix& rhs, const std::size_t colStart, const std::size_t colEnd) noexcept;
		Matrix(const Vector<T, ProviderT>& rhs, const std::size_t startOffset, const std::size_t nRows, const std::size_t nCols) noexcept;

		~Matrix() noexcept;

		[[nodiscard]] std::vector<T> Get() const noexcept;
		[[nodiscard]] std::vector<T> Get(std::size_t column) const noexcept;

		// initializers
		template<typename U>
		constexpr Matrix& CopyFrom(U&& rhs) noexcept;
		constexpr Matrix& Fill(const T value) noexcept;
		constexpr Matrix& Reciprocal() noexcept;
		constexpr Matrix& LinSpace(const T x0, const T x1) noexcept;
		constexpr Matrix& MakeIdentity() noexcept;

		// utilities
		constexpr Vector<T, ProviderT> Flatten() const noexcept;
		void SetColumn(const Vector<T, ProviderT>& columnVector, const std::size_t column) noexcept;
		constexpr unsigned Rows() const noexcept { return _buffer.nRows; }
		constexpr unsigned Cols() const noexcept { return _buffer.nCols; }

		// Level-1 BLAS
		[[nodiscard]] Matrix Add(const Matrix& rhs, const T alpha = T(1)) noexcept;
		Matrix& AddEqual(const Matrix& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None, const T alpha = T(1),
						 const T beta = T(1)) noexcept;
		Matrix& Scale(const T alpha) noexcept;
		Matrix& ElementWiseProduct(const Matrix<T, ProviderT>& rhs, const T alpha = T(1)) noexcept;
		[[nodiscard]] T EuclideanNorm() const noexcept;

		// Level-2 BLAS
		// y = alpha * A * x + beta * y
		[[nodiscard]] Vector<T, ProviderT> Dot(const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1), const T beta = T(0)) const noexcept;
		void Dot(Vector<T, ProviderT>& out, const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1), const T beta = T(0)) const noexcept;

		Matrix& AddEqualBroadcast(const Vector<T, ProviderT>& rhs, const bool rowWise = true, const T alpha = T(1));
		Matrix& AddEqualBroadcast(const Vector<T, ProviderT>& rhs, const Vector<T, ProviderT>& cache, const bool rowWise = true, const T alpha = T(1));

		[[nodiscard]] Vector<T, ProviderT> RowWiseSum() const noexcept;
		void RowWiseSum(Vector<T, ProviderT>& out) const noexcept;
		void RowWiseSum(Vector<T, ProviderT>& out, Vector<T, ProviderT>& cache) const noexcept;
		[[nodiscard]] Vector<T, ProviderT> ColumnWiseSum() const noexcept;
		void ColumnWiseSum(Vector<T, ProviderT>& out) const noexcept;
		void ColumnWiseSum(Vector<T, ProviderT>& out, Vector<T, ProviderT>& cache) const noexcept;

		void ScaleColumns(const Vector<T, ProviderT>& alpha) noexcept;

		// Level-3 BLAS
		// A = alpha * B * C + beta * A
		[[nodiscard]] Matrix Multiply(const Matrix& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None, const T alpha = T(1),
									  const T beta = T(0)) const noexcept;
		void Multiply(Matrix& out, const Matrix& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None, const T alpha = T(1),
					  const T beta = T(0)) const noexcept;
		[[nodiscard]] Matrix SubMultiply(const Matrix& rhs, const size_t rowStart, const size_t colStart, const size_t nRows, const size_t nCols, const size_t colRhsStart, const size_t nColsRhs,
										 const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None, const T alpha = T(1),
										 const T beta = T(0)) const noexcept;
		void SubMultiply(Matrix& out, const Matrix& rhs, const size_t rowStart, const size_t colStart, const size_t nRows, const size_t nCols, const size_t colRhsStart, const size_t nColsRhs,
						 const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None, const T alpha = T(1),
						 const T beta = T(0)) const noexcept;

		/**
		 * Invert inplace - WARNING, use a solver for higher performance and better accuracy
		 */
		void Invert(const MatrixOperation lhsOperation = MatrixOperation::None) noexcept;

		// random
		Matrix& RandomUniform(const unsigned seed = 1234) noexcept;
		Matrix& RandomGaussian(const unsigned seed = 1234) noexcept;
		Matrix& RandomShuffle(const unsigned seed = 1234) noexcept;
		Matrix& RandomShufflePair(Matrix& other, const unsigned seed = 1234) noexcept;
		Matrix& RandomShuffleColumns(const unsigned seed = 1234) noexcept;

		// Extra
		[[nodiscard]] int AbsoluteMinimumIndex() const noexcept;
		[[nodiscard]] int AbsoluteMaximumIndex() const noexcept;
		[[nodiscard]] T AbsoluteMinimum() const noexcept;
		[[nodiscard]] T AbsoluteMaximum() const noexcept;
		[[nodiscard]] T Minimum() const noexcept;
		[[nodiscard]] T Maximum() const noexcept;
		[[nodiscard]] T Sum() const noexcept;
		[[nodiscard]] Vector<int, ProviderT> ColumnWiseArgAbsMinimum() const noexcept;
		void ColumnWiseArgAbsMinimum(Vector<int, ProviderT>& out) const noexcept;
		[[nodiscard]] Vector<int, ProviderT> ColumnWiseArgAbsMaximum() const noexcept;
		void ColumnWiseArgAbsMaximum(Vector<int, ProviderT>& out) const noexcept;

	private:
		void SetUp(const std::size_t nCols) noexcept;

	private:
		la::buffer::MemoryTile<ProviderT, Domain> _buffer;
		std::vector<std::unique_ptr<Vector<T, ProviderT>>> _columns {};

		friend void KroneckerProduct(Matrix<T, ProviderT>& out, const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs, const T alpha);
	};

	// static API
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> KroneckerProduct(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs, const T alpha = T(1));
	template<typename T, Provider ProviderT>
	void KroneckerProduct(Matrix<T, ProviderT>& out, const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs, const T alpha = T(1));


}	 // namespace la



#include "Impl/Matrix.tpp"
