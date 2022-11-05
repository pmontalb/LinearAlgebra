
#pragma once

#include "Impl/Buffer.h"
#include "Matrix.h"
#include "Vector.h"

#include "Buffers/TridiagonalMemoryBuffer.h"

#include "SparseMatrix.h"

namespace la
{
	template<typename T, Provider ProviderT>
	class TridiagonalMatrix
	{
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

	public:
		struct Row
		{
			T low;
			T diag;
			T high;
			Row(const T low_, const T diag_, const T high_) noexcept : low(low_), diag(diag_), high(high_) {}
		};
		// constructors
		TridiagonalMatrix() = default;

		TridiagonalMatrix(const std::vector<Row>& rows) noexcept;

		template<typename LowerDiag, typename MainDiag, typename UpperDiag>
		TridiagonalMatrix(LowerDiag&& lowerDiagonal, MainDiag&& mainDiagonal, UpperDiag&& upperDiagonal) noexcept;
		TridiagonalMatrix(const TridiagonalMatrix& rhs) noexcept;
		TridiagonalMatrix(TridiagonalMatrix&& rhs) noexcept;
		TridiagonalMatrix& operator=(const TridiagonalMatrix& rhs) noexcept;
		TridiagonalMatrix& operator=(TridiagonalMatrix&& rhs) noexcept;

		// initializers
		TridiagonalMatrix& MakeIdentity() noexcept;

		// returns the dense equivalent
		[[nodiscard]] std::vector<T> Get() const noexcept;

		// Utilities
		[[nodiscard]] constexpr auto Rows() const noexcept { return _diagonal.Size(); }
		[[nodiscard]] constexpr auto Cols() const noexcept { return _diagonal.Size(); }
		[[nodiscard]] constexpr auto Size() const noexcept { return Rows() * Cols(); }
		[[nodiscard]] constexpr auto NonZeroes() const noexcept { return 3 * _diagonal.Size(); }
		[[nodiscard]] constexpr const auto& GetBuffer() const noexcept { return _buffer; }
		[[nodiscard]] constexpr auto& GetBuffer() noexcept { return _buffer; }

		[[nodiscard]] Matrix<T, ProviderT> AsDense() const noexcept;
		[[nodiscard]] SparseMatrix<T, ProviderT> AsSparse() const noexcept;
		[[nodiscard]] const Vector<T, ProviderT>& GetLowerDiagonal() const noexcept;
		[[nodiscard]] const Vector<T, ProviderT>& GetDiagonal() const noexcept;
		[[nodiscard]] const Vector<T, ProviderT>& GetUpperDiagonal() const noexcept;

		template<typename OStream>
		[[nodiscard]] friend OStream& operator<<(OStream& os, const TridiagonalMatrix& m)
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

		// BLAS
		[[nodiscard]] Vector<T, ProviderT> Dot(const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1), const T beta = T(0)) const noexcept;
		void Dot(Vector<T, ProviderT>& out, const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1), const T beta = T(0)) const noexcept;

		[[nodiscard]] Matrix<T, ProviderT> Multiply(const Matrix<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
													const T beta = T(0)) const noexcept;
		void Multiply(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1), const T beta = T(0)) const noexcept;

	private:
		void SyncBuffers() noexcept;
	private:
		Vector<T, ProviderT> _lowerDiagonal {};
		Vector<T, ProviderT> _diagonal {};
		Vector<T, ProviderT> _upperDiagonal {};

		buffer::TridiagonalMemoryBuffer<ProviderT, Domain> _buffer{};
	};

	// static API
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator*(const SparseMatrix<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> operator*(const SparseMatrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept;
}	 // namespace la

#include "Impl/TridiagonalMatrix.tpp"
