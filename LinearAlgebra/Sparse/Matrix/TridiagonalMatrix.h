
#pragma once

#include "Dense/Matrix/Matrix.h"
#include "Dense/Vector/Vector.h"
#include "Npy++.h"
#include "SparseMatrix.h"

#include <filesystem>

namespace la
{
	template<typename T, Provider ProviderT>
	class TridiagonalMatrix
	{
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

	public:
		using ScalarType = std::remove_const_t<T>;
		static constexpr Provider ProviderValue = ProviderT;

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

		[[nodiscard]] Matrix<T, ProviderT> AsDense() const noexcept;
		[[nodiscard]] SparseMatrix<T, ProviderT> AsSparse() const noexcept;
		[[nodiscard]] const Vector<T, ProviderT>& GetLowerDiagonal() const noexcept;
		[[nodiscard]] const Vector<T, ProviderT>& GetDiagonal() const noexcept;
		[[nodiscard]] const Vector<T, ProviderT>& GetUpperDiagonal() const noexcept;

		template<typename OStream>
		friend OStream& operator<<(OStream& os, const TridiagonalMatrix& m)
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

		// Serialization (.npz archive with "lower", "diagonal", "upper")
		void ToBinaryFile(const std::filesystem::path& file) const noexcept;
		void FromBinaryFile(const std::filesystem::path& file) noexcept;

		// BLAS
		[[nodiscard]] Vector<T, ProviderT> Dot(const VectorView<const T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
											   const T beta = T(0)) const noexcept;
		void Dot(Vector<T, ProviderT>& out, const VectorView<const T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
				 const T beta = T(0)) const noexcept;

		[[nodiscard]] Matrix<T, ProviderT> Multiply(const MatrixView<const T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
													const T beta = T(0)) const noexcept;
		void Multiply(Matrix<T, ProviderT>& out, const MatrixView<const T, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
					  const T beta = T(0)) const noexcept;

		[[nodiscard]] TridiagonalMatrix Transpose() const noexcept;
		void Transpose(TridiagonalMatrix& ret) const noexcept;

	private:
		Vector<T, ProviderT> _lowerDiagonal {};
		Vector<T, ProviderT> _diagonal {};
		Vector<T, ProviderT> _upperDiagonal {};
	};

	// static API
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator*(const TridiagonalMatrix<T, ProviderT>& lhs, const std::type_identity_t<VectorView<const T, ProviderT>>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> operator*(const TridiagonalMatrix<T, ProviderT>& lhs, const std::type_identity_t<MatrixView<const T, ProviderT>>& rhs) noexcept;
}	 // namespace la

#include "TridiagonalMatrix.tpp"
