#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Dense/Matrix/Matrix.h"
#include "Dense/Vector/Vector.h"
#include "Npy++.h"
#include "Sparse/Enums/SparseFormat.h"
#include "Sparse/Vector/SparseVector.h"
#include "Utilities/Concepts.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <type_traits>
#include <vector>

namespace la
{
	template<typename T, Provider ProviderT, SparseFormat FormatT = SparseFormat::CSR>
	class SparseMatrix;

	template<typename T, Provider ProviderT, SparseFormat FormatT = SparseFormat::CSR>
	class SparseMatrixView;

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	class SparseMatrixBase: public detail::SparseMatrixBaseTag
	{
	public:
		using ValueType = T;
		using ScalarType = std::remove_const_t<T>;
		static constexpr MathDomain Domain = DomainTypeTraits<ScalarType>::Domain;
		static constexpr Provider ProviderValue = ProviderT;
		static constexpr SparseFormat Format = FormatT;
		static constexpr bool IsMutable = !std::is_const_v<T>;

	protected:
		constexpr SparseMatrixBase() noexcept = default;

		[[nodiscard]] constexpr DerivedT& Self() noexcept { return static_cast<DerivedT&>(*this); }
		[[nodiscard]] constexpr const DerivedT& Self() const noexcept { return static_cast<const DerivedT&>(*this); }

	public:
		// Utilities
		[[nodiscard]] constexpr std::size_t Rows() const noexcept { return Self().RowsImpl(); }
		[[nodiscard]] constexpr std::size_t Cols() const noexcept { return Self().ColsImpl(); }
		[[nodiscard]] constexpr std::size_t Size() const noexcept { return Rows() * Cols(); }
		[[nodiscard]] constexpr bool Empty() const noexcept { return Size() == 0; }
		[[nodiscard]] constexpr std::size_t NonZeroes() const noexcept { return Self().NonZeroesImpl(); }
		[[nodiscard]] constexpr std::size_t OuterSize() const noexcept { return FormatT == SparseFormat::CSR ? Rows() : Cols(); }
		[[nodiscard]] constexpr std::size_t InnerSize() const noexcept { return FormatT == SparseFormat::CSR ? Cols() : Rows(); }

		[[nodiscard]] constexpr const ScalarType* ValuesData() const noexcept { return Self().ValuesDataImpl(); }
		[[nodiscard]] constexpr ScalarType* ValuesData() noexcept
			requires IsMutable
		{
			return Self().ValuesDataImpl();
		}
		[[nodiscard]] constexpr const int* InnerIndicesData() const noexcept { return Self().InnerIndicesDataImpl(); }
		[[nodiscard]] constexpr const int* OuterPointersData() const noexcept { return Self().OuterPointersDataImpl(); }
		[[nodiscard]] constexpr std::uintptr_t ThirdPartyHandle() const noexcept { return Self().ThirdPartyHandleImpl(); }

		// Dense views over the underlying CSR/CSC arrays
		[[nodiscard]] constexpr VectorView<T, ProviderT> Values() noexcept
			requires IsMutable
		{
			return VectorView<T, ProviderT>(ValuesData(), NonZeroes(), 1);
		}
		[[nodiscard]] constexpr VectorView<const ScalarType, ProviderT> Values() const noexcept
		{
			return VectorView<const ScalarType, ProviderT>(ValuesData(), NonZeroes(), 1);
		}
		[[nodiscard]] constexpr VectorView<const int, ProviderT> InnerIndices() const noexcept
		{
			return VectorView<const int, ProviderT>(InnerIndicesData(), NonZeroes(), 1);
		}
		[[nodiscard]] constexpr VectorView<const int, ProviderT> OuterPointers() const noexcept
		{
			return VectorView<const int, ProviderT>(OuterPointersData(), OuterSize() == 0 ? 0 : OuterSize() + 1, 1);
		}

		// Zero-copy views
		[[nodiscard]] constexpr SparseMatrixView<T, ProviderT, FormatT> View() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr SparseMatrixView<const ScalarType, ProviderT, FormatT> View() const noexcept;

		[[nodiscard]] constexpr SparseMatrixView<T, ProviderT, FlipSparseFormat(FormatT)> Transposed() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr SparseMatrixView<const ScalarType, ProviderT, FlipSparseFormat(FormatT)> Transposed() const noexcept;

		// Zero-copy O(1) Row view for Host CSR / Column view for Host CSC
		[[nodiscard]] constexpr SparseVectorView<T, ProviderT> Row(const std::size_t row) noexcept
			requires (IsMutable && FormatT == SparseFormat::CSR && OnHost<ProviderT>());
		[[nodiscard]] constexpr SparseVectorView<const ScalarType, ProviderT> Row(const std::size_t row) const noexcept
			requires (FormatT == SparseFormat::CSR && OnHost<ProviderT>());

		[[nodiscard]] constexpr SparseVectorView<T, ProviderT> Column(const std::size_t col) noexcept
			requires (IsMutable && FormatT == SparseFormat::CSC && OnHost<ProviderT>());
		[[nodiscard]] constexpr SparseVectorView<const ScalarType, ProviderT> Column(const std::size_t col) const noexcept
			requires (FormatT == SparseFormat::CSC && OnHost<ProviderT>());

		// Dense conversion (column-major)
		[[nodiscard]] std::vector<ScalarType> Get() const noexcept;
		[[nodiscard]] Matrix<ScalarType, ProviderT> AsDense() const noexcept;

		// Compressed format conversion (CSR <-> CSC)
		template<SparseFormat TargetFormat>
		[[nodiscard]] SparseMatrix<ScalarType, ProviderT, TargetFormat> ConvertFormat() const noexcept;

		// Serialization (SciPy-compatible .npz archive with "shape", "indptr", "indices", "data")
		void ToBinaryFile(const std::filesystem::path& file) const noexcept;

		// BLAS
		[[nodiscard]] Vector<ScalarType, ProviderT> Dot(const VectorView<const ScalarType, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
														const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		void Dot(Vector<ScalarType, ProviderT>& out, const VectorView<const ScalarType, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
				 const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		void Dot(Vector<ScalarType, ProviderT>& out, const VectorView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer,
				 const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;

		// WARNING: the functions below require the same sparsity pattern
		template<SparseMatrixExpression OtherMatT>
		[[nodiscard]] SparseMatrix<ScalarType, ProviderT, FormatT> Add(const OtherMatT& rhs, const ScalarType alpha = ScalarType(1)) const noexcept;

		template<SparseMatrixExpression OtherMatT>
		DerivedT& AddEqual(const OtherMatT& rhs, const ScalarType alpha = ScalarType(1)) noexcept
			requires IsMutable;

		DerivedT& Scale(const ScalarType alpha) noexcept
			requires IsMutable;

		[[nodiscard]] Matrix<ScalarType, ProviderT> Multiply(const MatrixView<const ScalarType, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
															 const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		void Multiply(Matrix<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
					  const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;

		[[nodiscard]] Matrix<ScalarType, ProviderT> Multiply(const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer,
															 const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1),
															 const ScalarType beta = ScalarType(0)) const noexcept;
		void Multiply(Matrix<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer,
					  const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;

		[[nodiscard]] Matrix<ScalarType, ProviderT> Multiply(const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer, const bool preprocess,
															 const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1),
															 const ScalarType beta = ScalarType(0)) const noexcept;
		void Multiply(Matrix<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer, const bool preprocess,
					  const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;

		// Sparse x Sparse multiplication (SpGEMM -> CSR)
		template<SparseMatrixExpression OtherMatT>
			requires (std::same_as<ScalarType, typename std::remove_cvref_t<OtherMatT>::ScalarType> && ProviderT == std::remove_cvref_t<OtherMatT>::ProviderValue && OnHost<ProviderT>())
		[[nodiscard]] SparseMatrix<ScalarType, ProviderT, SparseFormat::CSR> Multiply(const OtherMatT& rhs) const noexcept;
	};
}	 // namespace la
