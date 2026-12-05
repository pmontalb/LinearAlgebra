
#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Dense/Enums/TensorLayout.h"
#include "Dense/Matrix/Matrix.h"
#include "Utilities/Concepts.h"
#include "Utilities/Dimensions.h"
#include "Utilities/ForwardDeclarations.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>

namespace la
{
	template<typename DerivedT, typename T, Provider ProviderT, TensorLayout LayoutT = TensorLayout::RowColSlice, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic,
			 std::size_t SlicesT = Dynamic, std::size_t StrideRowT = Dynamic, std::size_t StrideColT = Dynamic, std::size_t StrideSliceT = Dynamic>
	class TensorBase: public detail::TensorBaseTag
	{
	public:
		using ValueType = T;
		using ScalarType = std::remove_const_t<T>;
		using Derived = DerivedT;
		using LayoutTraits = TensorLayoutTraits<LayoutT>;
		static constexpr Provider ProviderValue = ProviderT;
		static constexpr MathDomain Domain = DomainTypeTraits<ScalarType>::Domain;
		static constexpr TensorLayout Layout = LayoutT;
		static constexpr MatrixLayout SliceMatrixLayout = LayoutTraits::SliceMatrixLayout;
		static constexpr bool IsMutable = !std::is_const_v<T>;
		static constexpr std::size_t StaticRows = RowsT;
		static constexpr std::size_t StaticCols = ColsT;
		static constexpr std::size_t StaticSlices = SlicesT;
		static constexpr std::size_t StaticStrideRow = StrideRowT;
		static constexpr std::size_t StaticStrideCol = StrideColT;
		static constexpr std::size_t StaticStrideSlice = StrideSliceT;

	protected:
		constexpr TensorBase() noexcept = default;

		[[nodiscard]] constexpr Derived& Self() noexcept { return static_cast<Derived&>(*this); }
		[[nodiscard]] constexpr const Derived& Self() const noexcept { return static_cast<const Derived&>(*this); }

		[[nodiscard]] constexpr std::array<std::size_t, 3> LogicalDimsArray() const noexcept { return { Rows(), Cols(), Slices() }; }
		[[nodiscard]] constexpr std::array<std::size_t, 3> StridesArray() const noexcept { return { StrideRow(), StrideCol(), StrideSlice() }; }

	public:
		[[nodiscard]] constexpr const ScalarType* Data() const noexcept { return Self().DataImpl(); }
		[[nodiscard]] constexpr ScalarType* Data() noexcept
			requires IsMutable
		{
			return Self().DataImpl();
		}

		[[nodiscard]] constexpr std::size_t Rows() const noexcept { return Self().RowsImpl(); }
		[[nodiscard]] constexpr std::size_t Cols() const noexcept { return Self().ColsImpl(); }
		[[nodiscard]] constexpr std::size_t Slices() const noexcept { return Self().SlicesImpl(); }
		[[nodiscard]] constexpr std::size_t Matrices() const noexcept { return Slices(); }
		[[nodiscard]] constexpr std::size_t Tiles() const noexcept { return Slices(); }
		[[nodiscard]] constexpr std::size_t Size() const noexcept { return Rows() * Cols() * Slices(); }

		[[nodiscard]] constexpr std::size_t PaddedRows() const noexcept { return Self().PaddedRowsImpl(); }
		[[nodiscard]] constexpr std::size_t PaddedCols() const noexcept { return Self().PaddedColsImpl(); }
		[[nodiscard]] constexpr std::size_t PaddedSlices() const noexcept { return Self().PaddedSlicesImpl(); }
		[[nodiscard]] constexpr std::size_t PaddedSize() const noexcept { return PaddedRows() * PaddedCols() * PaddedSlices(); }

		[[nodiscard]] constexpr std::size_t StrideRow() const noexcept { return Self().StrideRowImpl(); }
		[[nodiscard]] constexpr std::size_t StrideCol() const noexcept { return Self().StrideColImpl(); }
		[[nodiscard]] constexpr std::size_t StrideSlice() const noexcept { return Self().StrideSliceImpl(); }

		[[nodiscard]] constexpr bool Empty() const noexcept { return Rows() == 0 || Cols() == 0 || Slices() == 0 || Data() == nullptr; }
		[[nodiscard]] constexpr bool IsPadded() const noexcept { return PaddedRows() > Rows() || PaddedCols() > Cols() || PaddedSlices() > Slices(); }
		[[nodiscard]] constexpr bool IsContiguous() const noexcept
		{
			if (Empty())
				return true;
			const auto dims = LogicalDimsArray();
			const auto strides = StridesArray();
			constexpr auto order = LayoutTraits::Order;
			return strides[order[0]] == 1 && strides[order[1]] == dims[order[0]] && strides[order[2]] == dims[order[0]] * dims[order[1]];
		}

		// zero-copy views & slicing
		[[nodiscard]] constexpr TensorView<ValueType, ProviderT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT> View() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr TensorView<const ScalarType, ProviderT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT> View() const noexcept;
		[[nodiscard]] constexpr TensorView<const ScalarType, ProviderT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT> ConstView() const noexcept;

		[[nodiscard]] constexpr TensorView<ValueType, ProviderT, LayoutT, Dynamic, Dynamic, Dynamic, StrideRowT, StrideColT, StrideSliceT>
		SubTensor(const std::size_t rowStart, const std::size_t nRows, const std::size_t colStart, const std::size_t nCols, const std::size_t sliceStart,
				  const std::size_t nSlices) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr TensorView<const ScalarType, ProviderT, LayoutT, Dynamic, Dynamic, Dynamic, StrideRowT, StrideColT, StrideSliceT>
		SubTensor(const std::size_t rowStart, const std::size_t nRows, const std::size_t colStart, const std::size_t nCols, const std::size_t sliceStart,
				  const std::size_t nSlices) const noexcept;

		[[nodiscard]] constexpr DenseMatrixView<ValueType, ProviderT, TensorLayoutTraits<LayoutT>::SliceMatrixLayout, RowsT, ColsT, StrideRowT, StrideColT>
		Slice(const std::size_t slice) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr DenseMatrixView<const ScalarType, ProviderT, TensorLayoutTraits<LayoutT>::SliceMatrixLayout, RowsT, ColsT, StrideRowT, StrideColT>
		Slice(const std::size_t slice) const noexcept;
		[[nodiscard]] constexpr auto GetMatrix(const std::size_t slice) noexcept
			requires IsMutable
		{
			return Slice(slice);
		}
		[[nodiscard]] constexpr auto GetMatrix(const std::size_t slice) const noexcept { return Slice(slice); }

		[[nodiscard]] constexpr DenseMatrixView<ValueType, ProviderT, MatrixLayout::ColumnMajor, RowsT, SlicesT, StrideRowT, StrideSliceT> ColSlice(const std::size_t col) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr DenseMatrixView<const ScalarType, ProviderT, MatrixLayout::ColumnMajor, RowsT, SlicesT, StrideRowT, StrideSliceT>
		ColSlice(const std::size_t col) const noexcept;

		[[nodiscard]] constexpr DenseMatrixView<ValueType, ProviderT, MatrixLayout::ColumnMajor, ColsT, SlicesT, StrideColT, StrideSliceT> RowSlice(const std::size_t row) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr DenseMatrixView<const ScalarType, ProviderT, MatrixLayout::ColumnMajor, ColsT, SlicesT, StrideColT, StrideSliceT>
		RowSlice(const std::size_t row) const noexcept;

		[[nodiscard]] constexpr VectorView<ValueType, ProviderT, RowsT, StrideRowT> FiberRow(const std::size_t col, const std::size_t slice) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr VectorView<const ScalarType, ProviderT, RowsT, StrideRowT> FiberRow(const std::size_t col, const std::size_t slice) const noexcept;

		[[nodiscard]] constexpr VectorView<ValueType, ProviderT, ColsT, StrideColT> FiberCol(const std::size_t row, const std::size_t slice) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr VectorView<const ScalarType, ProviderT, ColsT, StrideColT> FiberCol(const std::size_t row, const std::size_t slice) const noexcept;

		[[nodiscard]] constexpr VectorView<ValueType, ProviderT, SlicesT, StrideSliceT> FiberSlice(const std::size_t row, const std::size_t col) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr VectorView<const ScalarType, ProviderT, SlicesT, StrideSliceT> FiberSlice(const std::size_t row, const std::size_t col) const noexcept;

		[[nodiscard]] constexpr VectorView<ValueType, ProviderT, Dynamic, 1> AsVector() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr VectorView<const ScalarType, ProviderT, Dynamic, 1> AsVector() const noexcept;

		template<TensorLayout TargetLayoutT>
		[[nodiscard]] Tensor<ScalarType, ProviderT, TargetLayoutT, RowsT, ColsT, SlicesT> ToLayout() const noexcept;

		// host download & compile-time gated host element access (disallowed on device buffers)
		[[nodiscard]] std::vector<ScalarType> Get() const noexcept;
		[[nodiscard]] std::vector<ScalarType> Get(const std::size_t slice) const noexcept { return Slice(slice).Get(); }
		[[nodiscard]] std::vector<ScalarType> Get(const std::size_t column, const std::size_t slice) const noexcept { return FiberRow(column, slice).Get(); }

		[[nodiscard]] constexpr ScalarType operator[](const std::size_t i) const noexcept
			requires (OnHost<ProviderT>())
		{
			LA_ASSUME(i < Size());
			if (IsContiguous())
				return Data()[i];
			constexpr auto order = LayoutTraits::Order;
			const auto dims = LogicalDimsArray();
			const auto strides = StridesArray();
			const std::size_t c0 = i % dims[order[0]];
			const std::size_t rem = i / dims[order[0]];
			const std::size_t c1 = rem % dims[order[1]];
			const std::size_t c2 = rem / dims[order[1]];
			return Data()[c0 * strides[order[0]] + c1 * strides[order[1]] + c2 * strides[order[2]]];
		}

		[[nodiscard]] constexpr ScalarType& operator[](const std::size_t i) noexcept
			requires (IsMutable && OnHost<ProviderT>())
		{
			LA_ASSUME(i < Size());
			if (IsContiguous())
				return Data()[i];
			constexpr auto order = LayoutTraits::Order;
			const auto dims = LogicalDimsArray();
			const auto strides = StridesArray();
			const std::size_t c0 = i % dims[order[0]];
			const std::size_t rem = i / dims[order[0]];
			const std::size_t c1 = rem % dims[order[1]];
			const std::size_t c2 = rem / dims[order[1]];
			return Data()[c0 * strides[order[0]] + c1 * strides[order[1]] + c2 * strides[order[2]]];
		}

		[[nodiscard]] constexpr ScalarType operator()(const std::size_t i, const std::size_t j, const std::size_t k) const noexcept
			requires (OnHost<ProviderT>())
		{
			LA_ASSUME(i < Rows());
			LA_ASSUME(j < Cols());
			LA_ASSUME(k < Slices());
			return Data()[i * StrideRow() + j * StrideCol() + k * StrideSlice()];
		}

		[[nodiscard]] constexpr ScalarType& operator()(const std::size_t i, const std::size_t j, const std::size_t k) noexcept
			requires (IsMutable && OnHost<ProviderT>())
		{
			LA_ASSUME(i < Rows());
			LA_ASSUME(j < Cols());
			LA_ASSUME(k < Slices());
			return Data()[i * StrideRow() + j * StrideCol() + k * StrideSlice()];
		}

#if defined(__cpp_multidimensional_subscript) && __cpp_multidimensional_subscript >= 202110L
		[[nodiscard]] constexpr ScalarType operator[](const std::size_t i, const std::size_t j, const std::size_t k) const noexcept
			requires (OnHost<ProviderT>())
		{
			return (*this)(i, j, k);
		}
		[[nodiscard]] constexpr ScalarType& operator[](const std::size_t i, const std::size_t j, const std::size_t k) noexcept
			requires (IsMutable && OnHost<ProviderT>())
		{
			return (*this)(i, j, k);
		}
#endif

		// initializers
		template<TensorExpression OtherTenT>
		constexpr Derived& CopyFrom(const OtherTenT& rhs) noexcept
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

		template<MatrixExpression MatT>
		void SetSlice(const MatT& mat, const std::size_t slice) noexcept
			requires IsMutable;
		template<MatrixExpression MatT>
		void SetMatrix(const MatT& mat, const std::size_t slice) noexcept
			requires IsMutable
		{
			SetSlice(mat, slice);
		}
		template<VectorExpression VecT>
		void SetColumn(const VecT& columnVector, const std::size_t column, const std::size_t slice) noexcept
			requires IsMutable;

		// BLAS & Tensor ops
		template<TensorExpression OtherTenT>
		[[nodiscard]] auto Add(const OtherTenT& rhs, const ScalarType alpha = ScalarType(1)) const noexcept;
		template<TensorExpression OtherTenT>
		Derived& AddEqual(const OtherTenT& rhs, const ScalarType alpha = ScalarType(1)) noexcept
			requires IsMutable;
		Derived& Scale(const ScalarType alpha) noexcept
			requires IsMutable;
		template<TensorExpression OtherTenT>
		Derived& ElementWiseProduct(const OtherTenT& rhs, const ScalarType alpha = ScalarType(1)) noexcept
			requires IsMutable;
		[[nodiscard]] ScalarType EuclideanNorm() const noexcept;

		template<MatrixExpression MatAT, MatrixExpression MatBT>
		static void BatchedKroneckerProduct(Tensor<ScalarType, ProviderT, TensorLayout::RowColSlice>& out, const MatAT& lhs, const MatBT& rhs,
											const ScalarType alpha = ScalarType(1)) noexcept;

		[[nodiscard]] DenseMatrix<ScalarType, ProviderT, MatrixLayout::ColumnMajor> SliceWiseSum() const noexcept;
		template<MatrixExpression OutMatT>
		void SliceWiseSum(OutMatT& out) const noexcept
			requires std::remove_cvref_t<OutMatT>::IsMutable;
		[[nodiscard]] DenseMatrix<ScalarType, ProviderT, MatrixLayout::ColumnMajor> CubeWiseSum() const noexcept { return SliceWiseSum(); }
		template<MatrixExpression OutMatT>
		void CubeWiseSum(OutMatT& out) const noexcept
			requires std::remove_cvref_t<OutMatT>::IsMutable
		{
			SliceWiseSum(out);
		}

		template<TensorExpression OtherTenT>
		[[nodiscard]] Tensor<ScalarType, ProviderT, TensorLayout::RowColSlice> BatchedMultiply(const OtherTenT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
																							   const MatrixOperation rhsOperation = MatrixOperation::None,
																							   const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		template<TensorExpression OutTenT, TensorExpression OtherTenT>
		void BatchedMultiply(OutTenT& out, const OtherTenT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
							 const MatrixOperation rhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1),
							 const ScalarType beta = ScalarType(0)) const noexcept
			requires std::remove_cvref_t<OutTenT>::IsMutable;
		template<MatrixExpression MatT>
		[[nodiscard]] Tensor<ScalarType, ProviderT, TensorLayout::RowColSlice> BatchedMultiply(const MatT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
																							   const MatrixOperation rhsOperation = MatrixOperation::None,
																							   const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		template<TensorExpression OutTenT, MatrixExpression MatT>
		void BatchedMultiply(OutTenT& out, const MatT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
							 const MatrixOperation rhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1),
							 const ScalarType beta = ScalarType(0)) const noexcept
			requires std::remove_cvref_t<OutTenT>::IsMutable;

		template<MatrixExpression MatT>
		[[nodiscard]] DenseMatrix<ScalarType, ProviderT, MatrixLayout::ColumnMajor> BatchedDot(const MatT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
																							   const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		template<MatrixExpression OutMatT, MatrixExpression MatT>
		void BatchedDot(OutMatT& out, const MatT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1),
						const ScalarType beta = ScalarType(0)) const noexcept
			requires std::remove_cvref_t<OutMatT>::IsMutable;

		template<VectorExpression VecT>
		[[nodiscard]] DenseMatrix<ScalarType, ProviderT, MatrixLayout::ColumnMajor> BatchedDot(const VecT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
																							   const ScalarType alpha = ScalarType(1), const ScalarType beta = ScalarType(0)) const noexcept;
		template<MatrixExpression OutMatT, VectorExpression VecT>
		void BatchedDot(OutMatT& out, const VecT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None, const ScalarType alpha = ScalarType(1),
						const ScalarType beta = ScalarType(0)) const noexcept
			requires std::remove_cvref_t<OutMatT>::IsMutable;

		// random & reductions
		Derived& RandomUniform(const unsigned seed = 1234) noexcept
			requires IsMutable;
		Derived& RandomGaussian(const unsigned seed = 1234) noexcept
			requires IsMutable;

		[[nodiscard]] int AbsoluteMinimumIndex() const noexcept;
		[[nodiscard]] int AbsoluteMaximumIndex() const noexcept;
		[[nodiscard]] ScalarType AbsoluteMinimum() const noexcept;
		[[nodiscard]] ScalarType AbsoluteMaximum() const noexcept;
		[[nodiscard]] ScalarType Minimum() const noexcept;
		[[nodiscard]] ScalarType Maximum() const noexcept;
		[[nodiscard]] ScalarType Sum() const noexcept;

		// operators
		template<TensorExpression OtherTenT>
		[[nodiscard]] auto operator+(const OtherTenT& rhs) const noexcept;
		template<TensorExpression OtherTenT>
		Derived& operator+=(const OtherTenT& rhs) noexcept
			requires IsMutable
		{
			return AddEqual(rhs, ScalarType(1));
		}

		template<TensorExpression OtherTenT>
		[[nodiscard]] auto operator-(const OtherTenT& rhs) const noexcept;
		template<TensorExpression OtherTenT>
		Derived& operator-=(const OtherTenT& rhs) noexcept
			requires IsMutable
		{
			return AddEqual(rhs, ScalarType(-1));
		}

		template<TensorExpression OtherTenT>
		[[nodiscard]] auto operator%(const OtherTenT& rhs) const noexcept;
		template<TensorExpression OtherTenT>
		Derived& operator%=(const OtherTenT& rhs) noexcept
			requires IsMutable
		{
			return ElementWiseProduct(rhs, ScalarType(1));
		}

		[[nodiscard]] Tensor<ScalarType, ProviderT, LayoutT, RowsT, ColsT, SlicesT> operator*(const ScalarType rhs) const noexcept;
		Derived& operator*=(const ScalarType rhs) noexcept
			requires IsMutable
		{
			return Scale(rhs);
		}

		template<TensorExpression OtherTenT>
		[[nodiscard]] auto operator*(const OtherTenT& rhs) const noexcept;

		template<MatrixExpression MatT>
		[[nodiscard]] DenseMatrix<ScalarType, ProviderT, MatrixLayout::ColumnMajor> operator*(const MatT& rhs) const noexcept;

		template<VectorExpression VecT>
		[[nodiscard]] DenseMatrix<ScalarType, ProviderT, MatrixLayout::ColumnMajor> operator*(const VecT& rhs) const noexcept;

		// binary I/O
		void ToBinaryFile(const std::filesystem::path& file, const bool compressed = false, const std::string& mode = "w") const noexcept;
		void FromBinaryFile(const std::filesystem::path& file, const bool compressed = false, const bool useMemoryMapping = false) noexcept
			requires IsMutable;
	};
}	 // namespace la
