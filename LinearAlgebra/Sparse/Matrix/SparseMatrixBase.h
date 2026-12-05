#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Dense/Matrix/Matrix.h"
#include "Dense/Vector/Vector.h"
#include "Npy++.h"
#include "Routines/Device/Backend/Sparse/Blas/Level2.h"
#include "Routines/Device/Backend/Sparse/Blas/Level3.h"
#include "Routines/Device/Backend/Sparse/CuSparseCsrHandle.h"
#include "Routines/Host/Backend/Sparse/MklCsrHandle.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level2.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level3.h"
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
	template<typename T, MemoryDomain DomainT, SparseFormat FormatT = SparseFormat::CSR>
	class SparseMatrix;

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT = SparseFormat::CSR>
	class SparseMatrixView;

	template<typename DerivedT, typename T, MemoryDomain DomainT, SparseFormat FormatT>
	class SparseMatrixBase: public detail::SparseMatrixBaseTag
	{
	public:
		using ValueType = T;
		using ScalarType = std::remove_const_t<T>;
		static constexpr MathDomain Domain = DomainTypeTraits<ScalarType>::Domain;
		static constexpr MemoryDomain DomainValue = DomainT;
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
		[[nodiscard]] constexpr VectorView<T, DomainT> Values() noexcept
			requires IsMutable
		{
			return VectorView<T, DomainT>(ValuesData(), NonZeroes(), 1);
		}
		[[nodiscard]] constexpr VectorView<const ScalarType, DomainT> Values() const noexcept
		{
			return VectorView<const ScalarType, DomainT>(ValuesData(), NonZeroes(), 1);
		}
		[[nodiscard]] constexpr VectorView<const int, DomainT> InnerIndices() const noexcept
		{
			return VectorView<const int, DomainT>(InnerIndicesData(), NonZeroes(), 1);
		}
		[[nodiscard]] constexpr VectorView<const int, DomainT> OuterPointers() const noexcept
		{
			return VectorView<const int, DomainT>(OuterPointersData(), OuterSize() == 0 ? 0 : OuterSize() + 1, 1);
		}

		// Zero-copy views
		[[nodiscard]] constexpr SparseMatrixView<T, DomainT, FormatT> View() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr SparseMatrixView<const ScalarType, DomainT, FormatT> View() const noexcept;

		[[nodiscard]] constexpr SparseMatrixView<T, DomainT, FlipSparseFormat(FormatT)> Transposed() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr SparseMatrixView<const ScalarType, DomainT, FlipSparseFormat(FormatT)> Transposed() const noexcept;

		// Zero-copy O(1) Row view for Host CSR / Column view for Host CSC
		[[nodiscard]] constexpr SparseVectorView<T, DomainT> Row(const std::size_t row) noexcept
			requires (IsMutable && FormatT == SparseFormat::CSR && OnHost<DomainT>());
		[[nodiscard]] constexpr SparseVectorView<const ScalarType, DomainT> Row(const std::size_t row) const noexcept
			requires (FormatT == SparseFormat::CSR && OnHost<DomainT>());

		[[nodiscard]] constexpr SparseVectorView<T, DomainT> Column(const std::size_t col) noexcept
			requires (IsMutable && FormatT == SparseFormat::CSC && OnHost<DomainT>());
		[[nodiscard]] constexpr SparseVectorView<const ScalarType, DomainT> Column(const std::size_t col) const noexcept
			requires (FormatT == SparseFormat::CSC && OnHost<DomainT>());

		// Dense conversion (column-major)
		[[nodiscard]] std::vector<ScalarType> Get() const noexcept;
		[[nodiscard]] Matrix<ScalarType, DomainT> AsDense() const noexcept;

		// Compressed format conversion (CSR <-> CSC)
		template<SparseFormat TargetFormat>
		[[nodiscard]] SparseMatrix<ScalarType, DomainT, TargetFormat> ConvertFormat() const noexcept;

		// Serialization (SciPy-compatible .npz archive with "shape", "indptr", "indices", "data")
		void ToBinaryFile(const std::filesystem::path& file) const noexcept;

		// BLAS
		[[nodiscard]] Vector<ScalarType, DomainT> Dot(const VectorView<const ScalarType, DomainT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
														const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		void Dot(Vector<ScalarType, DomainT>& out, const VectorView<const ScalarType, DomainT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
				 const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		void Dot(Vector<ScalarType, DomainT>& out, const VectorView<const ScalarType, DomainT>& rhs, Vector<ScalarType, DomainT>& workBuffer,
				 const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;

		// WARNING: the functions below require the same sparsity pattern
		template<SparseMatrixExpression OtherMatT>
		[[nodiscard]] SparseMatrix<ScalarType, DomainT, FormatT> Add(const OtherMatT& rhs, const ScalarType alpha = ScalarType(1)) const noexcept;

		template<SparseMatrixExpression OtherMatT>
		DerivedT& AddEqual(const OtherMatT& rhs, const ScalarType alpha = ScalarType(1)) noexcept
			requires IsMutable;

		DerivedT& Scale(const ScalarType alpha) noexcept
			requires IsMutable;

		[[nodiscard]] Matrix<ScalarType, DomainT> Multiply(const MatrixView<const ScalarType, DomainT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
															 const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		void Multiply(Matrix<ScalarType, DomainT>& out, const MatrixView<const ScalarType, DomainT>& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
					  const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;

		[[nodiscard]] Matrix<ScalarType, DomainT> Multiply(const MatrixView<const ScalarType, DomainT>& rhs, Vector<ScalarType, DomainT>& workBuffer,
															 const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1),
															 const ScalarType beta = ScalarType(0)) const noexcept;
		void Multiply(Matrix<ScalarType, DomainT>& out, const MatrixView<const ScalarType, DomainT>& rhs, Vector<ScalarType, DomainT>& workBuffer,
					  const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;

		[[nodiscard]] Matrix<ScalarType, DomainT> Multiply(const MatrixView<const ScalarType, DomainT>& rhs, Vector<ScalarType, DomainT>& workBuffer, const bool preprocess,
															 const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1),
															 const ScalarType beta = ScalarType(0)) const noexcept;
		void Multiply(Matrix<ScalarType, DomainT>& out, const MatrixView<const ScalarType, DomainT>& rhs, Vector<ScalarType, DomainT>& workBuffer, const bool preprocess,
					  const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;

		// Sparse x Sparse multiplication (SpGEMM -> CSR)
		template<SparseMatrixExpression OtherMatT>
			requires (std::same_as<ScalarType, typename std::remove_cvref_t<OtherMatT>::ScalarType> && DomainT == std::remove_cvref_t<OtherMatT>::DomainValue && OnHost<DomainT>())
		[[nodiscard]] SparseMatrix<ScalarType, DomainT, SparseFormat::CSR> Multiply(const OtherMatT& rhs) const noexcept;
	};
}	 // namespace la
