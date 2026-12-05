
#pragma once

#include "Dense/Blas/BlasExtensions.h"
#include "Dense/Blas/Level2.h"
#include "Dense/Blas/Level3.h"
#include "Dense/Enums/MatrixLayout.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Dense/Vector/Vector.h"
#include "Utilities/Concepts.h"
#include "Utilities/Dimensions.h"
#include "Utilities/ForwardDeclarations.h"

#include <cassert>
#include <cstddef>
#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>

namespace la
{
	template<typename DerivedT, typename T, Provider ProviderT, MatrixLayout LayoutT = MatrixLayout::ColumnMajor, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic,
			 std::size_t RowStrideT = (LayoutT == MatrixLayout::ColumnMajor ? std::size_t { 1 } : Dynamic),
			 std::size_t ColStrideT = (LayoutT == MatrixLayout::RowMajor ? std::size_t { 1 } : Dynamic)>
	class MatrixBase: public detail::MatrixBaseTag
	{
	public:
		using ValueType = T;
		using ScalarType = std::remove_const_t<T>;
		using Derived = DerivedT;
		static constexpr Provider ProviderValue = ProviderT;
		static constexpr MathDomain Domain = DomainTypeTraits<ScalarType>::Domain;
		static constexpr MatrixLayout Layout = LayoutT;
		static constexpr MatrixLayout OppositeLayout = (LayoutT == MatrixLayout::ColumnMajor) ? MatrixLayout::RowMajor : MatrixLayout::ColumnMajor;
		static constexpr bool IsMutable = !std::is_const_v<T>;
		static constexpr std::size_t StaticRows = RowsT;
		static constexpr std::size_t StaticCols = ColsT;
		static constexpr std::size_t StaticRowStride = RowStrideT;
		static constexpr std::size_t StaticColStride = ColStrideT;

	protected:
		constexpr MatrixBase() noexcept = default;

		[[nodiscard]] constexpr Derived& Self() noexcept { return static_cast<Derived&>(*this); }
		[[nodiscard]] constexpr const Derived& Self() const noexcept { return static_cast<const Derived&>(*this); }

	public:
		[[nodiscard]] constexpr const ScalarType* Data() const noexcept { return Self().DataImpl(); }
		[[nodiscard]] constexpr ScalarType* Data() noexcept
			requires IsMutable
		{
			return Self().DataImpl();
		}

		[[nodiscard]] constexpr std::size_t Rows() const noexcept { return Self().RowsImpl(); }
		[[nodiscard]] constexpr std::size_t Cols() const noexcept { return Self().ColsImpl(); }
		[[nodiscard]] constexpr std::size_t Size() const noexcept { return Rows() * Cols(); }
		[[nodiscard]] constexpr std::size_t PaddedRows() const noexcept { return Self().PaddedRowsImpl(); }
		[[nodiscard]] constexpr std::size_t PaddedCols() const noexcept { return Self().PaddedColsImpl(); }
		[[nodiscard]] constexpr std::size_t PaddedSize() const noexcept { return PaddedRows() * PaddedCols(); }
		[[nodiscard]] constexpr std::size_t RowStride() const noexcept { return Self().RowStrideImpl(); }
		[[nodiscard]] constexpr std::size_t ColStride() const noexcept { return Self().ColStrideImpl(); }
		[[nodiscard]] constexpr std::size_t LeadingDimension() const noexcept { return LayoutT == MatrixLayout::ColumnMajor ? ColStride() : RowStride(); }
		[[nodiscard]] constexpr bool Empty() const noexcept { return Rows() == 0 || Cols() == 0 || Data() == nullptr; }
		[[nodiscard]] constexpr bool IsInnerContiguous() const noexcept { return LayoutT == MatrixLayout::ColumnMajor ? (RowStride() == 1) : (ColStride() == 1); }
		[[nodiscard]] constexpr bool IsContiguous() const noexcept
		{
			if (Empty())
				return true;
			return LayoutT == MatrixLayout::ColumnMajor ? (RowStride() == 1 && ColStride() == Rows()) : (ColStride() == 1 && RowStride() == Cols());
		}
		[[nodiscard]] constexpr bool IsPadded() const noexcept { return PaddedRows() > Rows() || PaddedCols() > Cols(); }

		// zero-copy views & projections
		[[nodiscard]] constexpr DenseMatrixView<ValueType, ProviderT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT> View() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr DenseMatrixView<const ScalarType, ProviderT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT> View() const noexcept;
		[[nodiscard]] constexpr DenseMatrixView<const ScalarType, ProviderT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT> ConstView() const noexcept;

		[[nodiscard]] constexpr DenseMatrixView<ValueType, ProviderT, LayoutT, Dynamic, Dynamic, RowStrideT, ColStrideT> SubMatrix(const std::size_t rowStart, const std::size_t nRows,
																																   const std::size_t colStart, const std::size_t nCols) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr DenseMatrixView<const ScalarType, ProviderT, LayoutT, Dynamic, Dynamic, RowStrideT, ColStrideT> SubMatrix(const std::size_t rowStart, const std::size_t nRows,
																																		  const std::size_t colStart,
																																		  const std::size_t nCols) const noexcept;

		template<std::size_t SubRowsT, std::size_t SubColsT>
		[[nodiscard]] constexpr DenseMatrixView<ValueType, ProviderT, LayoutT, SubRowsT, SubColsT, RowStrideT, ColStrideT> SubMatrix(const std::size_t rowStart,
																																	 const std::size_t colStart) noexcept
			requires IsMutable;
		template<std::size_t SubRowsT, std::size_t SubColsT>
		[[nodiscard]] constexpr DenseMatrixView<const ScalarType, ProviderT, LayoutT, SubRowsT, SubColsT, RowStrideT, ColStrideT> SubMatrix(const std::size_t rowStart,
																																			const std::size_t colStart) const noexcept;

		[[nodiscard]] constexpr DenseMatrixView<ValueType, ProviderT, OppositeLayout, ColsT, RowsT, ColStrideT, RowStrideT> TransposeView() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr DenseMatrixView<const ScalarType, ProviderT, OppositeLayout, ColsT, RowsT, ColStrideT, RowStrideT> TransposeView() const noexcept;

		[[nodiscard]] constexpr VectorView<ValueType, ProviderT, RowsT, RowStrideT> Column(const std::size_t column) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr VectorView<const ScalarType, ProviderT, RowsT, RowStrideT> Column(const std::size_t column) const noexcept;
		[[nodiscard]] constexpr VectorView<ValueType, ProviderT, RowsT, RowStrideT> Col(const std::size_t column) noexcept
			requires IsMutable
		{
			return Column(column);
		}
		[[nodiscard]] constexpr VectorView<const ScalarType, ProviderT, RowsT, RowStrideT> Col(const std::size_t column) const noexcept { return Column(column); }

		[[nodiscard]] constexpr VectorView<ValueType, ProviderT, ColsT, ColStrideT> Row(const std::size_t row) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr VectorView<const ScalarType, ProviderT, ColsT, ColStrideT> Row(const std::size_t row) const noexcept;

		[[nodiscard]] constexpr VectorView<ValueType, ProviderT, Dynamic, 1> AsVector() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr VectorView<const ScalarType, ProviderT, Dynamic, 1> AsVector() const noexcept;

		template<MatrixLayout TargetLayoutT>
		[[nodiscard]] auto ToLayout() const noexcept;

		// host download & compile-time gated host element access (disallowed on device buffers)
		[[nodiscard]] std::vector<ScalarType> Get() const noexcept;
		[[nodiscard]] std::vector<ScalarType> Get(const std::size_t column) const noexcept { return Column(column).Get(); }

		[[nodiscard]] constexpr ScalarType operator[](const std::size_t i) const noexcept
			requires (OnHost<ProviderT>())
		{
			LA_ASSUME(i < Size());
			if (IsContiguous())
				return Data()[i];
			if constexpr (LayoutT == MatrixLayout::ColumnMajor)
				return (*this)(i % Rows(), i / Rows());
			else
				return (*this)(i / Cols(), i % Cols());
		}

		[[nodiscard]] constexpr ScalarType& operator[](const std::size_t i) noexcept
			requires (IsMutable && OnHost<ProviderT>())
		{
			LA_ASSUME(i < Size());
			if (IsContiguous())
				return Data()[i];
			if constexpr (LayoutT == MatrixLayout::ColumnMajor)
				return (*this)(i % Rows(), i / Rows());
			else
				return (*this)(i / Cols(), i % Cols());
		}

		[[nodiscard]] constexpr ScalarType operator()(const std::size_t i, const std::size_t j) const noexcept
			requires (OnHost<ProviderT>())
		{
			LA_ASSUME(i < Rows());
			LA_ASSUME(j < Cols());
			return Data()[i * RowStride() + j * ColStride()];
		}

		[[nodiscard]] constexpr ScalarType& operator()(const std::size_t i, const std::size_t j) noexcept
			requires (IsMutable && OnHost<ProviderT>())
		{
			LA_ASSUME(i < Rows());
			LA_ASSUME(j < Cols());
			return Data()[i * RowStride() + j * ColStride()];
		}

#if defined(__cpp_multidimensional_subscript) && __cpp_multidimensional_subscript >= 202110L
		[[nodiscard]] constexpr ScalarType operator[](const std::size_t i, const std::size_t j) const noexcept
			requires (OnHost<ProviderT>())
		{
			return (*this)(i, j);
		}
		[[nodiscard]] constexpr ScalarType& operator[](const std::size_t i, const std::size_t j) noexcept
			requires (IsMutable && OnHost<ProviderT>())
		{
			return (*this)(i, j);
		}
#endif

		// initializers
		template<MatrixExpression OtherMatT>
		constexpr Derived& CopyFrom(const OtherMatT& rhs) noexcept
			requires IsMutable;
		constexpr Derived& CopyFrom(const std::vector<ScalarType>& rhs) noexcept
			requires IsMutable;
		constexpr Derived& Fill(const ScalarType value) noexcept
			requires IsMutable;
		constexpr Derived& ZeroPadding() noexcept
			requires IsMutable;
		constexpr Derived& Reciprocal() noexcept
			requires IsMutable;
		constexpr Derived& LinSpace(const ScalarType x0, const ScalarType x1) noexcept
			requires IsMutable;
		constexpr Derived& MakeIdentity() noexcept
			requires IsMutable;
		constexpr Derived& Transpose() noexcept
			requires IsMutable;

		template<VectorExpression VecT>
		void SetColumn(const VecT& columnVector, const std::size_t column) noexcept
			requires IsMutable;
		template<VectorExpression VecT>
		void SetRow(const VecT& rowVector, const std::size_t row) noexcept
			requires IsMutable;

		// Level-1 BLAS
		template<MatrixExpression OtherMatT>
		[[nodiscard]] DenseMatrix<ScalarType, ProviderT, LayoutT> Add(const OtherMatT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
																	  const MatrixOperation rhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1),
																	  const ScalarType beta = ScalarType(1)) const noexcept;
		template<MatrixExpression OtherMatT>
		Derived& AddEqual(const OtherMatT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None,
						  const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(1)) noexcept
			requires IsMutable;
		Derived& Scale(const ScalarType alpha) noexcept
			requires IsMutable;
		template<MatrixExpression OtherMatT>
		Derived& ElementWiseProduct(const OtherMatT& rhs, const ScalarType alpha = ScalarType(1)) noexcept
			requires IsMutable;
		[[nodiscard]] ScalarType EuclideanNorm() const noexcept;

		// Level-2 BLAS
		template<VectorExpression VecT>
		[[nodiscard]] Vector<ScalarType, ProviderT, (RowsT == ColsT ? RowsT : Dynamic)> Dot(const VecT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
																							  const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		template<VectorExpression OutVecT, VectorExpression InVecT>
		void Dot(OutVecT& out, const InVecT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1),
				 const ScalarType beta = ScalarType(0)) const noexcept
			requires std::remove_cvref_t<OutVecT>::IsMutable;

		template<VectorExpression VecT>
		Derived& AddEqualBroadcast(const VecT& rhs, const bool rowWise = true, const ScalarType alpha = ScalarType(1)) noexcept
			requires IsMutable;
		template<VectorExpression VecT, VectorExpression CacheVecT>
		Derived& AddEqualBroadcast(const VecT& rhs, const CacheVecT& cache, const bool rowWise = true, const ScalarType alpha = ScalarType(1)) noexcept
			requires IsMutable;

		template<MatrixExpression OutMatT, VectorExpression LhsVecT, VectorExpression RhsVecT>
		static void KroneckerProduct(OutMatT& out, const LhsVecT& lhs, const RhsVecT& rhs, const ScalarType alpha = ScalarType(1)) noexcept
			requires std::remove_cvref_t<OutMatT>::IsMutable;

		[[nodiscard]] Vector<ScalarType, ProviderT, RowsT> RowWiseSum() const noexcept;
		template<VectorExpression OutVecT>
		void RowWiseSum(OutVecT& out) const noexcept
			requires std::remove_cvref_t<OutVecT>::IsMutable;
		template<VectorExpression OutVecT, VectorExpression CacheVecT>
		void RowWiseSum(OutVecT& out, const CacheVecT& onesCache) const noexcept
			requires std::remove_cvref_t<OutVecT>::IsMutable;

		[[nodiscard]] Vector<ScalarType, ProviderT, ColsT> ColumnWiseSum() const noexcept;
		template<VectorExpression OutVecT>
		void ColumnWiseSum(OutVecT& out) const noexcept
			requires std::remove_cvref_t<OutVecT>::IsMutable;
		template<VectorExpression OutVecT, VectorExpression CacheVecT>
		void ColumnWiseSum(OutVecT& out, const CacheVecT& onesCache) const noexcept
			requires std::remove_cvref_t<OutVecT>::IsMutable;

		template<VectorExpression VecT>
		Derived& ScaleColumns(const VecT& rhs) noexcept
			requires IsMutable;

		// Level-3 BLAS
		template<MatrixExpression OtherMatT>
		[[nodiscard]] DenseMatrix<ScalarType, ProviderT, LayoutT, (RowsT == ColsT ? RowsT : Dynamic),
								  (std::remove_cvref_t<OtherMatT>::StaticRows == std::remove_cvref_t<OtherMatT>::StaticCols ? std::remove_cvref_t<OtherMatT>::StaticCols : Dynamic)>
		Multiply(const OtherMatT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None,
				 const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		template<MatrixExpression OutMatT, MatrixExpression OtherMatT>
		void Multiply(OutMatT& out, const OtherMatT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None,
					  const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept
			requires std::remove_cvref_t<OutMatT>::IsMutable;
		template<MatrixExpression OutMatT, MatrixExpression OtherMatT>
		void SubMultiply(OutMatT& out, const OtherMatT& rhs, const std::size_t nRowsA, const std::size_t nColsA, const std::size_t nColsB,
						 const MatrixOperation lhsOperation = MatrixOperation::None, const MatrixOperation rhsOperation = MatrixOperation::None,
						 const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept
			requires std::remove_cvref_t<OutMatT>::IsMutable;
		template<MatrixExpression OutMatT, MatrixExpression OtherMatT>
		void SubMultiply(OutMatT& out, const OtherMatT& rhs, const std::size_t rowStartA, const std::size_t colStartA, const std::size_t nRowsA,
						 const std::size_t nColsA, const std::size_t colStartB, const std::size_t nColsB, const MatrixOperation lhsOperation = MatrixOperation::None,
						 const MatrixOperation rhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1),
						 const ScalarType beta = ScalarType(0)) const noexcept
			requires std::remove_cvref_t<OutMatT>::IsMutable;

		// random
		Derived& RandomUniform(const unsigned seed = 1234) noexcept
			requires IsMutable;
		Derived& RandomGaussian(const unsigned seed = 1234) noexcept
			requires IsMutable;
		Derived& RandomShuffleColumns(const unsigned seed = 1234) noexcept
			requires IsMutable;
		template<MatrixExpression OtherMatT>
		Derived& RandomShuffleColumnsPair(OtherMatT& other, const unsigned seed = 1234) noexcept
			requires (IsMutable && std::remove_cvref_t<OtherMatT>::IsMutable);

		// reductions
		[[nodiscard]] ScalarType AbsoluteMinimum() const noexcept;
		[[nodiscard]] ScalarType AbsoluteMaximum() const noexcept;
		[[nodiscard]] ScalarType Minimum() const noexcept;
		[[nodiscard]] ScalarType Maximum() const noexcept;
		[[nodiscard]] ScalarType Sum() const noexcept;

		[[nodiscard]] Vector<int, ProviderT, ColsT> ColumnWiseArgAbsMinimum() const noexcept;
		template<VectorExpression OutVecT>
		void ColumnWiseArgAbsMinimum(OutVecT& out) const noexcept
			requires std::remove_cvref_t<OutVecT>::IsMutable;
		[[nodiscard]] Vector<int, ProviderT, ColsT> ColumnWiseArgAbsMaximum() const noexcept;
		template<VectorExpression OutVecT>
		void ColumnWiseArgAbsMaximum(OutVecT& out) const noexcept
			requires std::remove_cvref_t<OutVecT>::IsMutable;

		// operators
		template<MatrixExpression OtherMatT>
		[[nodiscard]] auto operator+(const OtherMatT& rhs) const noexcept;
		template<MatrixExpression OtherMatT>
		Derived& operator+=(const OtherMatT& rhs) noexcept
			requires IsMutable
		{
			return AddEqual(rhs, MatrixOperation::None, MatrixOperation::None, ScalarType(1), ScalarType(1));
		}

		template<MatrixExpression OtherMatT>
		[[nodiscard]] auto operator-(const OtherMatT& rhs) const noexcept;
		template<MatrixExpression OtherMatT>
		Derived& operator-=(const OtherMatT& rhs) noexcept
			requires IsMutable
		{
			return AddEqual(rhs, MatrixOperation::None, MatrixOperation::None, ScalarType(1), ScalarType(-1));
		}

		template<MatrixExpression OtherMatT>
		[[nodiscard]] auto operator%(const OtherMatT& rhs) const noexcept;
		template<MatrixExpression OtherMatT>
		Derived& operator%=(const OtherMatT& rhs) noexcept
			requires IsMutable
		{
			return ElementWiseProduct(rhs, ScalarType(1));
		}

		[[nodiscard]] DenseMatrix<ScalarType, ProviderT, LayoutT, RowsT, ColsT> operator*(const ScalarType rhs) const noexcept;
		Derived& operator*=(const ScalarType rhs) noexcept
			requires IsMutable
		{
			return Scale(rhs);
		}

		template<VectorExpression VecT>
		[[nodiscard]] auto operator*(const VecT& rhs) const noexcept;
		template<MatrixExpression OtherMatT>
		[[nodiscard]] auto operator*(const OtherMatT& rhs) const noexcept;

		// binary I/O
		void ToBinaryFile(const std::filesystem::path& file, const bool compressed = false, const std::string& mode = "w") const noexcept;
		void FromBinaryFile(const std::filesystem::path& file, const bool compressed = false, const bool useMemoryMapping = false) noexcept
			requires IsMutable;
	};
}	 // namespace la
