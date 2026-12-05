
#pragma once

#include "Dense/Matrix/Matrix.h"
#include "Dense/Vector/Vector.h"
#include "Npy++.h"
#include "Routines/Device/Kernels/Sparse/Blas/Tridiagonal/Level2.h"
#include "Routines/Device/Kernels/Sparse/Blas/Tridiagonal/Level3.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level2.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level3.h"
#include "SparseMatrix.h"

#include <filesystem>

namespace la
{
	template<typename T, MemoryDomain DomainT>
	class TridiagonalMatrix
	{
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

	public:
		using ScalarType = std::remove_const_t<T>;
		static constexpr MemoryDomain DomainValue = DomainT;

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

		[[nodiscard]] Matrix<T, DomainT> AsDense() const noexcept;
		[[nodiscard]] SparseMatrix<T, DomainT> AsSparse() const noexcept;
		[[nodiscard]] const Vector<T, DomainT>& GetLowerDiagonal() const noexcept;
		[[nodiscard]] const Vector<T, DomainT>& GetDiagonal() const noexcept;
		[[nodiscard]] const Vector<T, DomainT>& GetUpperDiagonal() const noexcept;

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
		[[nodiscard]] Vector<T, DomainT> Dot(const VectorView<const T, DomainT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
											   const T beta = T(0)) const noexcept;
		void Dot(Vector<T, DomainT>& out, const VectorView<const T, DomainT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
				 const T beta = T(0)) const noexcept;

		[[nodiscard]] Matrix<T, DomainT> Multiply(const MatrixView<const T, DomainT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
													const T beta = T(0)) const noexcept;
		void Multiply(Matrix<T, DomainT>& out, const MatrixView<const T, DomainT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const T alpha = T(1),
					  const T beta = T(0)) const noexcept;

		[[nodiscard]] TridiagonalMatrix Transpose() const noexcept;
		void Transpose(TridiagonalMatrix& ret) const noexcept;

	private:
		Vector<T, DomainT> _lowerDiagonal {};
		Vector<T, DomainT> _diagonal {};
		Vector<T, DomainT> _upperDiagonal {};
	};

	// static API
	template<typename T, MemoryDomain DomainT>
	Vector<T, DomainT> operator*(const TridiagonalMatrix<T, DomainT>& lhs, const std::type_identity_t<VectorView<const T, DomainT>>& rhs) noexcept;
	template<typename T, MemoryDomain DomainT>
	Matrix<T, DomainT> operator*(const TridiagonalMatrix<T, DomainT>& lhs, const std::type_identity_t<MatrixView<const T, DomainT>>& rhs) noexcept;
}	 // namespace la

#include "TridiagonalMatrix.tpp"
