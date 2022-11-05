
#pragma once

#include "Impl/Buffer.h"
#include "Vector.h"

#include "Buffers/MemoryTile.h"

#include <memory>

namespace la
{
	template<typename T, Provider ProviderT>
	class IDenseSolver;

	template<typename T, Provider ProviderT>
	class SparseMatrix;

	// Column-wise
	template<typename T, Provider ProviderT>
	class Matrix: public detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>
	{
		using Base = detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>;
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

		template<typename U, Provider P>
		friend class IDenseSolver;

		template<typename U, Provider P>
		friend class SparseMatrix;

	public:
		// constructors
		Matrix() = default;
		Matrix(const std::size_t nRows, const std::size_t nCols) noexcept;
		Matrix(const std::size_t nRows, const std::size_t nCols, const T value) noexcept;
		Matrix(const std::size_t nRows) noexcept;
		Matrix(const Matrix& rhs) noexcept;
		Matrix(Matrix&& rhs) noexcept;
		Matrix& operator=(const Matrix& rhs) noexcept;
		Matrix& operator=(Matrix&& rhs) noexcept;
		explicit Matrix(const std::vector<T>& rhs, const std::size_t nRows, const std::size_t nCols) noexcept;
		explicit Matrix(const Vector<T, ProviderT>& rhs) noexcept;
		// view only, doesn't own the memory
		explicit Matrix(const Matrix& rhs, const std::size_t colStart, const std::size_t colEnd) noexcept;
		explicit Matrix(const Vector<T, ProviderT>& rhs, const std::size_t startOffset, const std::size_t nRows, const std::size_t nCols) noexcept;

		~Matrix() noexcept;

		[[nodiscard]] std::vector<T> Get() const noexcept;
		[[nodiscard]] std::vector<T> Get(std::size_t column) const noexcept;
		[[nodiscard]] const Vector<T, ProviderT>& Column(std::size_t column) const noexcept;
		[[nodiscard]] Vector<T, ProviderT>& Column(std::size_t column) noexcept;


		// flat access
		[[nodiscard]] T operator[](const std::size_t i) const noexcept
		{
			if constexpr (!OnHost<ProviderT>())
			{
				// you should never use this when on device,
				// you need to write a kernel or use some predefined operation
				std::abort();
			}
			assert(i < _buffer.size);
			return _buffer.GetPointer()[i];
		}
		[[nodiscard]] T& operator[](const std::size_t i) noexcept
		{
			if constexpr (!OnHost<ProviderT>())
			{
				// you should never use this when on device,
				// you need to write a kernel or use some predefined operation
				std::abort();
			}
			assert(i < _buffer.size);
			return _buffer.GetPointer()[i];
		}
		// row-col access
		[[nodiscard]] T operator()(const std::size_t i, const std::size_t j) const noexcept
		{
			if constexpr (!OnHost<ProviderT>())
			{
				// you should never use this when on device,
				// you need to write a kernel or use some predefined operation
				std::abort();
			}
			assert(i < _buffer.nRows);
			assert(j < _buffer.nCols);
			return _buffer.GetPointer()[i + j * _buffer.nRows];
		}
		[[nodiscard]] T& operator()(const std::size_t i, const std::size_t j) noexcept
		{
			if constexpr (!OnHost<ProviderT>())
			{
				// you should never use this when on device,
				// you need to write a kernel or use some predefined operation
				std::abort();
			}
			assert(i < _buffer.nRows);
			assert(j < _buffer.nCols);
			return _buffer.GetPointer()[i + j * _buffer.nRows];
		}

		// initializers
		template<typename U>
		constexpr Matrix& CopyFrom(U&& rhs) noexcept;
		constexpr Matrix& Fill(const T value) noexcept;
		constexpr Matrix& Reciprocal() noexcept;
		constexpr Matrix& LinSpace(const T x0, const T x1) noexcept;
		constexpr Matrix& MakeIdentity() noexcept;
		constexpr Matrix& Transpose() noexcept;

		// utilities
		[[nodiscard]] constexpr Vector<T, ProviderT> Flatten() const noexcept;
		void SetColumn(const Vector<T, ProviderT>& columnVector, const std::size_t column) noexcept;
		[[nodiscard]] constexpr auto Rows() const noexcept { return _buffer.nRows; }
		[[nodiscard]] constexpr auto Cols() const noexcept { return _buffer.nCols; }
		[[nodiscard]] constexpr auto Size() const noexcept { return _buffer.size; }
		[[nodiscard]] constexpr auto Empty() const noexcept { return Size() == 0; }
		[[nodiscard]] constexpr const auto& GetBuffer() const noexcept { return _buffer; }
		[[nodiscard]] constexpr auto& GetBuffer() noexcept { return _buffer; }

		template<typename OStream>
		[[nodiscard]] friend OStream& operator<<(OStream& os, const Matrix& m)
		{
			const auto mat = m.Get();

			for (std::size_t i = 0; i < m.Rows(); ++i)
			{
				for (std::size_t j = 0; j < m.Cols(); ++j)
					os << mat[i + j * m.Rows()] << ",";
				os << "\n";
			}

			return os;
		}

		// Level-1 BLAS
		[[nodiscard]] Matrix Add(const Matrix& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None, const T alpha = T(1),
								 const T beta = T(1)) noexcept;
		Matrix& AddEqual(const Matrix& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None, const T alpha = T(1),
						 const T beta = T(1)) noexcept;
		Matrix& Scale(const T alpha) noexcept;
		Matrix& ElementWiseProduct(const Matrix<T, ProviderT>& rhs, const T alpha = T(1)) noexcept;
		[[nodiscard]] T EuclideanNorm() const noexcept;

		// Level-2 BLAS
		// y = alpha * A * x + beta * y
		[[nodiscard]] Vector<T, ProviderT> Dot(const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1), const T beta = T(0)) const noexcept;
		void Dot(Vector<T, ProviderT>& out, const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1), const T beta = T(0)) const noexcept;

		Matrix& AddEqualBroadcast(const Vector<T, ProviderT>& rhs, const bool rowWise = true, const T alpha = T(1)) noexcept;
		Matrix& AddEqualBroadcast(const Vector<T, ProviderT>& rhs, const Vector<T, ProviderT>& cache, const bool rowWise = true, const T alpha = T(1)) noexcept;
		static void KroneckerProduct(Matrix<T, ProviderT>& out, const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs, const T alpha) noexcept;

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

		// random
		Matrix& RandomUniform(const unsigned seed = 1234) noexcept;
		Matrix& RandomGaussian(const unsigned seed = 1234) noexcept;
		Matrix& RandomShuffle(const unsigned seed = 1234) noexcept;
		Matrix& RandomShufflePair(Matrix& other, const unsigned seed = 1234) noexcept;
		Matrix& RandomShuffleColumns(const unsigned seed = 1234) noexcept;
		Matrix& RandomShuffleColumnsPair(Matrix& other, const unsigned seed = 1234) noexcept;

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

		// operators
		[[nodiscard]] Matrix operator+(const Matrix& rhs) const noexcept;
		Matrix& operator+=(const Matrix& rhs) noexcept;
		[[nodiscard]] Matrix operator-(const Matrix& rhs) const noexcept;
		Matrix& operator-=(const Matrix& rhs) noexcept;
		[[nodiscard]] Matrix operator%(const Matrix& rhs) const noexcept;
		Matrix& operator%=(const Matrix& rhs) noexcept;
		[[nodiscard]] Matrix operator*(const T& rhs) const noexcept;
		Matrix& operator*=(const T& rhs) noexcept;
		[[nodiscard]] Vector<T, ProviderT> operator*(const Vector<T, ProviderT>& rhs) const noexcept;

	private:
		void SetUp(const std::size_t nCols) noexcept;

	private:
		la::buffer::MemoryTile<ProviderT, Domain> _buffer {};
		std::vector<Vector<T, ProviderT>> _columns {};
	};

	// static API
	template<typename T, Provider ProviderT>
	[[nodiscard]] constexpr Matrix<T, ProviderT> Eye(const std::size_t nRows) noexcept;

	template<typename T, Provider ProviderT>
	[[nodiscard]] constexpr Matrix<T, ProviderT> LinSpace(const T x0, const T x1, const std::size_t nRows, const std::size_t nCols) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Matrix<T, ProviderT> RandomUniform(const std::size_t nRows, const std::size_t nCols, const unsigned seed = 1234) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Matrix<T, ProviderT> RandomGaussian(const std::size_t nRows, const std::size_t nCols, const unsigned seed = 1234) noexcept;
	template<typename T, Provider ProviderT>
	void RandomShufflePair(Matrix<T, ProviderT>& v1, Matrix<T, ProviderT>& v2, const unsigned seed = 1234) noexcept;
	template<typename T, Provider ProviderT>
	void RandomShuffleColumnsPair(Matrix<T, ProviderT>& v1, Matrix<T, ProviderT>& v2, const unsigned seed = 1234) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Matrix<T, ProviderT> operator+(const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Matrix<T, ProviderT> operator-(const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Matrix<T, ProviderT> operator%(const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Matrix<T, ProviderT> operator*(const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Vector<T, ProviderT> operator*(const Matrix<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept;

	template<typename T, Provider ProviderT>
	[[nodiscard]] Matrix<T, ProviderT> KroneckerProduct(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs, const T alpha = T(1)) noexcept;
	template<typename T, Provider ProviderT>
	void KroneckerProduct(Matrix<T, ProviderT>& out, const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs, const T alpha = T(1)) noexcept;

	template<typename T, Provider ProviderT>
	[[nodiscard]] constexpr Matrix<T, ProviderT> ZerosLike(const Matrix<T, ProviderT>& rhs) noexcept;

	template<typename T, Provider ProviderT>
	[[nodiscard]] constexpr Matrix<T, ProviderT> Transpose(const Matrix<T, ProviderT>& A) noexcept;
	template<typename T, Provider ProviderT>
	constexpr void Transpose(Matrix<T, ProviderT>& AT, const Matrix<T, ProviderT>& A) noexcept;
}	 // namespace la


#include "Impl/Matrix.tpp"
