
#pragma once

#include "MatrixBase.h"

#include <cassert>
#include <cstdint>
#include <type_traits>

namespace la
{
	// Non-owning view over contiguous or strided 2D matrix data. Use T = const U for read-only views.
	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	class DenseMatrixView: public MatrixBase<DenseMatrixView<T, ProviderT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>, T, ProviderT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>
	{
	public:
		using MatrixBaseType = MatrixBase<DenseMatrixView<T, ProviderT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>, T, ProviderT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>;
		using ScalarType = typename MatrixBaseType::ScalarType;
		static constexpr MathDomain Domain = MatrixBaseType::Domain;
		static constexpr MatrixLayout Layout = LayoutT;
		static constexpr bool IsView = true;
		static constexpr bool IsMutable = MatrixBaseType::IsMutable;
		static constexpr std::size_t StaticPaddedRows = RowsT;
		static constexpr std::size_t StaticPaddedCols = ColsT;

		constexpr DenseMatrixView() noexcept = default;

		constexpr DenseMatrixView(T* const ptr, const std::size_t nRows, const std::size_t nCols, const std::size_t rowStride, const std::size_t colStride) noexcept
			: _nRows(nRows), _nCols(nCols), _rowStride(rowStride), _colStride(colStride), _data(ptr)
		{
			LA_ASSUME(rowStride >= 1);
			LA_ASSUME(colStride >= 1);
		}

		constexpr DenseMatrixView(T* const ptr, const std::size_t nRows, const std::size_t nCols, const std::size_t leadingDimension) noexcept
			: DenseMatrixView(ptr, nRows, nCols, LayoutT == MatrixLayout::ColumnMajor ? std::size_t { 1 } : leadingDimension,
							  LayoutT == MatrixLayout::RowMajor ? std::size_t { 1 } : leadingDimension)
		{
		}

		constexpr DenseMatrixView(T* const ptr, const std::size_t nRows, const std::size_t nCols) noexcept
			: DenseMatrixView(ptr, nRows, nCols, LayoutT == MatrixLayout::ColumnMajor ? nRows : nCols)
		{
		}

		template<std::size_t OtherRowsT, std::size_t OtherColsT, std::size_t OtherPaddedRowsT, std::size_t OtherPaddedColsT>
			requires (detail::AreStaticExtentsCompatible(RowsT, OtherRowsT) && detail::AreStaticExtentsCompatible(ColsT, OtherColsT))
		constexpr DenseMatrixView(DenseMatrix<ScalarType, ProviderT, LayoutT, OtherRowsT, OtherColsT, OtherPaddedRowsT, OtherPaddedColsT>& mat) noexcept
			: _nRows(mat.Rows()), _nCols(mat.Cols()), _rowStride(mat.RowStride()), _colStride(mat.ColStride()), _data(mat.Data())
		{
		}

		template<std::size_t OtherRowsT, std::size_t OtherColsT, std::size_t OtherPaddedRowsT, std::size_t OtherPaddedColsT>
			requires (!IsMutable && detail::AreStaticExtentsCompatible(RowsT, OtherRowsT) && detail::AreStaticExtentsCompatible(ColsT, OtherColsT))
		constexpr DenseMatrixView(const DenseMatrix<ScalarType, ProviderT, LayoutT, OtherRowsT, OtherColsT, OtherPaddedRowsT, OtherPaddedColsT>& mat) noexcept
			: _nRows(mat.Rows()), _nCols(mat.Cols()), _rowStride(mat.RowStride()), _colStride(mat.ColStride()), _data(mat.Data())
		{
		}

		template<typename OtherT, std::size_t OtherRowsT, std::size_t OtherColsT, std::size_t OtherRowStrideT, std::size_t OtherColStrideT>
			requires ((std::is_same_v<OtherT, T> || (!IsMutable && std::is_same_v<OtherT, ScalarType>)) && detail::AreStaticExtentsCompatible(RowsT, OtherRowsT)
					  && detail::AreStaticExtentsCompatible(ColsT, OtherColsT) && detail::AreStaticExtentsCompatible(RowStrideT, OtherRowStrideT)
					  && detail::AreStaticExtentsCompatible(ColStrideT, OtherColStrideT))
		constexpr DenseMatrixView(const DenseMatrixView<OtherT, ProviderT, LayoutT, OtherRowsT, OtherColsT, OtherRowStrideT, OtherColStrideT>& other) noexcept
			: _nRows(other.Rows()), _nCols(other.Cols()), _rowStride(other.RowStride()), _colStride(other.ColStride()), _data(other.Data())
		{
		}

		constexpr DenseMatrixView& operator=(const DenseMatrixView& rhs) noexcept
			requires IsMutable
		{
			return this->CopyFrom(rhs);
		}

		template<MatrixExpression OtherMatT>
		constexpr DenseMatrixView& operator=(const OtherMatT& rhs) noexcept
			requires IsMutable
		{
			return this->CopyFrom(rhs);
		}

		constexpr DenseMatrixView& Rebind(const DenseMatrixView& target) noexcept
		{
			_nRows.Set(target.Rows());
			_nCols.Set(target.Cols());
			_rowStride.Set(target.RowStride());
			_colStride.Set(target.ColStride());
			_data = target.Data();
			return *this;
		}

		template<typename OtherT, std::size_t OtherRowsT, std::size_t OtherColsT, std::size_t OtherRowStrideT, std::size_t OtherColStrideT>
			requires ((std::is_same_v<OtherT, T> || (!IsMutable && std::is_same_v<OtherT, ScalarType>)) && detail::AreStaticExtentsCompatible(RowsT, OtherRowsT)
					  && detail::AreStaticExtentsCompatible(ColsT, OtherColsT) && detail::AreStaticExtentsCompatible(RowStrideT, OtherRowStrideT)
					  && detail::AreStaticExtentsCompatible(ColStrideT, OtherColStrideT))
		constexpr DenseMatrixView& Rebind(const DenseMatrixView<OtherT, ProviderT, LayoutT, OtherRowsT, OtherColsT, OtherRowStrideT, OtherColStrideT>& target) noexcept
		{
			_nRows.Set(target.Rows());
			_nCols.Set(target.Cols());
			_rowStride.Set(target.RowStride());
			_colStride.Set(target.ColStride());
			_data = target.Data();
			return *this;
		}

	private:
		friend MatrixBaseType;

		[[nodiscard]] constexpr const ScalarType* DataImpl() const noexcept { return _data; }
		[[nodiscard]] constexpr ScalarType* DataImpl() noexcept
			requires IsMutable
		{
			return _data;
		}
		[[nodiscard]] constexpr std::size_t RowsImpl() const noexcept { return _nRows.Get(); }
		[[nodiscard]] constexpr std::size_t ColsImpl() const noexcept { return _nCols.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedRowsImpl() const noexcept { return _nRows.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedColsImpl() const noexcept { return _nCols.Get(); }
		[[nodiscard]] constexpr std::size_t RowStrideImpl() const noexcept { return _rowStride.Get(); }
		[[nodiscard]] constexpr std::size_t ColStrideImpl() const noexcept { return _colStride.Get(); }

		[[no_unique_address]] detail::ExtentStorage<RowsT> _nRows {};
		[[no_unique_address]] detail::ExtentStorage<ColsT> _nCols {};
		[[no_unique_address]] detail::ExtentStorage<RowStrideT> _rowStride { []() constexpr
																			 {
																				 if constexpr (RowStrideT == Dynamic)
																					 return detail::ExtentStorage<Dynamic> { 1 };
																				 else
																					 return detail::ExtentStorage<RowStrideT> {};
																			 }() };
		[[no_unique_address]] detail::ExtentStorage<ColStrideT> _colStride { []() constexpr
																			 {
																				 if constexpr (ColStrideT == Dynamic)
																					 return detail::ExtentStorage<Dynamic> { 1 };
																				 else
																					 return detail::ExtentStorage<ColStrideT> {};
																			 }() };
		T* _data = nullptr;
	};

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t RowStrideT = 1, std::size_t ColStrideT = Dynamic>
	using ColumnWiseMatrixView = DenseMatrixView<T, ProviderT, MatrixLayout::ColumnMajor, RowsT, ColsT, RowStrideT, ColStrideT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t RowStrideT = Dynamic, std::size_t ColStrideT = 1>
	using RowWiseMatrixView = DenseMatrixView<T, ProviderT, MatrixLayout::RowMajor, RowsT, ColsT, RowStrideT, ColStrideT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t RowStrideT = 1, std::size_t ColStrideT = Dynamic>
	using MatrixView = ColumnWiseMatrixView<T, ProviderT, RowsT, ColsT, RowStrideT, ColStrideT>;

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr DenseMatrixView<T, ProviderT, MatrixLayout::ColumnMajor, SizeT, 1, StrideT, Dynamic> VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::AsMatrix() noexcept
		requires IsMutable
	{
		return DenseMatrixView<ValueType, ProviderT, MatrixLayout::ColumnMajor, SizeT, 1, StrideT, Dynamic>(Data(), Size(), 1, Stride(), Size() * Stride());
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr DenseMatrixView<const std::remove_const_t<T>, ProviderT, MatrixLayout::ColumnMajor, SizeT, 1, StrideT, Dynamic>
	VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::AsMatrix() const noexcept
	{
		return DenseMatrixView<const ScalarType, ProviderT, MatrixLayout::ColumnMajor, SizeT, 1, StrideT, Dynamic>(Data(), Size(), 1, Stride(), Size() * Stride());
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr DenseMatrixView<T, ProviderT, MatrixLayout::RowMajor, 1, SizeT, Dynamic, StrideT> VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::AsRowMatrix() noexcept
		requires IsMutable
	{
		return DenseMatrixView<ValueType, ProviderT, MatrixLayout::RowMajor, 1, SizeT, Dynamic, StrideT>(Data(), 1, Size(), Size() * Stride(), Stride());
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr DenseMatrixView<const std::remove_const_t<T>, ProviderT, MatrixLayout::RowMajor, 1, SizeT, Dynamic, StrideT>
	VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::AsRowMatrix() const noexcept
	{
		return DenseMatrixView<const ScalarType, ProviderT, MatrixLayout::RowMajor, 1, SizeT, Dynamic, StrideT>(Data(), 1, Size(), Size() * Stride(), Stride());
	}
}	 // namespace la
