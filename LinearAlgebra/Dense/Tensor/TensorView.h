#pragma once

#include "TensorBase.h"

#include <cassert>
#include <type_traits>

namespace la
{
	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT, std::size_t StrideColT,
			 std::size_t StrideSliceT>
	class TensorView
		: public TensorBase<TensorView<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>, T, ProviderT, LayoutT, RowsT, ColsT, SlicesT,
							StrideRowT, StrideColT, StrideSliceT>
	{
	public:
		using TensorBaseType = TensorBase<TensorView<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>, T, ProviderT, LayoutT, RowsT, ColsT,
										  SlicesT, StrideRowT, StrideColT, StrideSliceT>;
		using ScalarType = typename TensorBaseType::ScalarType;
		static constexpr MathDomain Domain = TensorBaseType::Domain;
		static constexpr TensorLayout Layout = LayoutT;
		static constexpr bool IsView = true;
		static constexpr bool IsMutable = TensorBaseType::IsMutable;
		static constexpr std::size_t StaticPaddedRows = RowsT;
		static constexpr std::size_t StaticPaddedCols = ColsT;
		static constexpr std::size_t StaticPaddedSlices = SlicesT;

		constexpr TensorView() noexcept = default;

		constexpr TensorView(T* const ptr, const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices, const std::size_t strideRow,
							 const std::size_t strideCol, const std::size_t strideSlice) noexcept
			: _nRows(nRows), _nCols(nCols), _nSlices(nSlices), _strideRow(strideRow), _strideCol(strideCol), _strideSlice(strideSlice), _data(ptr)
		{
			LA_ASSUME(strideRow >= 1);
			LA_ASSUME(strideCol >= 1);
			LA_ASSUME(strideSlice >= 1);
		}

		constexpr TensorView(T* const ptr, const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices) noexcept
			: _nRows(nRows), _nCols(nCols), _nSlices(nSlices), _data(ptr)
		{
			const auto strides = ComputeTensorStrides<LayoutT>(nRows, nCols, nSlices);
			_strideRow.Set(strides[0]);
			_strideCol.Set(strides[1]);
			_strideSlice.Set(strides[2]);
		}

		template<std::size_t OtherRowsT, std::size_t OtherColsT, std::size_t OtherSlicesT, std::size_t OtherPaddedRowsT, std::size_t OtherPaddedColsT,
				 std::size_t OtherPaddedSlicesT>
			requires (detail::AreStaticExtentsCompatible(RowsT, OtherRowsT) && detail::AreStaticExtentsCompatible(ColsT, OtherColsT) && detail::AreStaticExtentsCompatible(SlicesT, OtherSlicesT))
		constexpr TensorView(Tensor<ScalarType, ProviderT, LayoutT, OtherRowsT, OtherColsT, OtherSlicesT, OtherPaddedRowsT, OtherPaddedColsT, OtherPaddedSlicesT>& ten) noexcept
			: _nRows(ten.Rows()),
			  _nCols(ten.Cols()),
			  _nSlices(ten.Slices()),
			  _strideRow(ten.StrideRow()),
			  _strideCol(ten.StrideCol()),
			  _strideSlice(ten.StrideSlice()),
			  _data(ten.Data())
		{
		}

		template<std::size_t OtherRowsT, std::size_t OtherColsT, std::size_t OtherSlicesT, std::size_t OtherPaddedRowsT, std::size_t OtherPaddedColsT,
				 std::size_t OtherPaddedSlicesT>
			requires (!IsMutable && detail::AreStaticExtentsCompatible(RowsT, OtherRowsT) && detail::AreStaticExtentsCompatible(ColsT, OtherColsT)
					  && detail::AreStaticExtentsCompatible(SlicesT, OtherSlicesT))
		constexpr TensorView(
			const Tensor<ScalarType, ProviderT, LayoutT, OtherRowsT, OtherColsT, OtherSlicesT, OtherPaddedRowsT, OtherPaddedColsT, OtherPaddedSlicesT>& ten) noexcept
			: _nRows(ten.Rows()),
			  _nCols(ten.Cols()),
			  _nSlices(ten.Slices()),
			  _strideRow(ten.StrideRow()),
			  _strideCol(ten.StrideCol()),
			  _strideSlice(ten.StrideSlice()),
			  _data(ten.Data())
		{
		}

		template<typename OtherT, std::size_t OtherRowsT, std::size_t OtherColsT, std::size_t OtherSlicesT, std::size_t OtherStrideRowT, std::size_t OtherStrideColT,
				 std::size_t OtherStrideSliceT>
			requires ((std::is_same_v<OtherT, T> || (!IsMutable && std::is_same_v<OtherT, ScalarType>)) && detail::AreStaticExtentsCompatible(RowsT, OtherRowsT)
					  && detail::AreStaticExtentsCompatible(ColsT, OtherColsT) && detail::AreStaticExtentsCompatible(SlicesT, OtherSlicesT)
					  && detail::AreStaticExtentsCompatible(StrideRowT, OtherStrideRowT) && detail::AreStaticExtentsCompatible(StrideColT, OtherStrideColT)
					  && detail::AreStaticExtentsCompatible(StrideSliceT, OtherStrideSliceT))
		constexpr TensorView(
			const TensorView<OtherT, ProviderT, LayoutT, OtherRowsT, OtherColsT, OtherSlicesT, OtherStrideRowT, OtherStrideColT, OtherStrideSliceT>& other) noexcept
			: _nRows(other.Rows()),
			  _nCols(other.Cols()),
			  _nSlices(other.Slices()),
			  _strideRow(other.StrideRow()),
			  _strideCol(other.StrideCol()),
			  _strideSlice(other.StrideSlice()),
			  _data(other.Data())
		{
		}

		constexpr TensorView& operator=(const TensorView& rhs) noexcept
			requires IsMutable
		{
			return this->CopyFrom(rhs);
		}

		template<TensorExpression OtherTenT>
		constexpr TensorView& operator=(const OtherTenT& rhs) noexcept
			requires IsMutable
		{
			return this->CopyFrom(rhs);
		}

		constexpr TensorView& Rebind(const TensorView& target) noexcept
		{
			_nRows.Set(target.Rows());
			_nCols.Set(target.Cols());
			_nSlices.Set(target.Slices());
			_strideRow.Set(target.StrideRow());
			_strideCol.Set(target.StrideCol());
			_strideSlice.Set(target.StrideSlice());
			_data = target.Data();
			return *this;
		}

		template<typename OtherT, std::size_t OtherRowsT, std::size_t OtherColsT, std::size_t OtherSlicesT, std::size_t OtherStrideRowT, std::size_t OtherStrideColT,
				 std::size_t OtherStrideSliceT>
			requires ((std::is_same_v<OtherT, T> || (!IsMutable && std::is_same_v<OtherT, ScalarType>)) && detail::AreStaticExtentsCompatible(RowsT, OtherRowsT)
					  && detail::AreStaticExtentsCompatible(ColsT, OtherColsT) && detail::AreStaticExtentsCompatible(SlicesT, OtherSlicesT)
					  && detail::AreStaticExtentsCompatible(StrideRowT, OtherStrideRowT) && detail::AreStaticExtentsCompatible(StrideColT, OtherStrideColT)
					  && detail::AreStaticExtentsCompatible(StrideSliceT, OtherStrideSliceT))
		constexpr TensorView& Rebind(
			const TensorView<OtherT, ProviderT, LayoutT, OtherRowsT, OtherColsT, OtherSlicesT, OtherStrideRowT, OtherStrideColT, OtherStrideSliceT>& target) noexcept
		{
			_nRows.Set(target.Rows());
			_nCols.Set(target.Cols());
			_nSlices.Set(target.Slices());
			_strideRow.Set(target.StrideRow());
			_strideCol.Set(target.StrideCol());
			_strideSlice.Set(target.StrideSlice());
			_data = target.Data();
			return *this;
		}

	private:
		friend TensorBaseType;

		[[nodiscard]] constexpr const ScalarType* DataImpl() const noexcept { return _data; }
		[[nodiscard]] constexpr ScalarType* DataImpl() noexcept
			requires IsMutable
		{
			return _data;
		}
		[[nodiscard]] constexpr std::size_t RowsImpl() const noexcept { return _nRows.Get(); }
		[[nodiscard]] constexpr std::size_t ColsImpl() const noexcept { return _nCols.Get(); }
		[[nodiscard]] constexpr std::size_t SlicesImpl() const noexcept { return _nSlices.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedRowsImpl() const noexcept { return _nRows.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedColsImpl() const noexcept { return _nCols.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedSlicesImpl() const noexcept { return _nSlices.Get(); }
		[[nodiscard]] constexpr std::size_t StrideRowImpl() const noexcept { return _strideRow.Get(); }
		[[nodiscard]] constexpr std::size_t StrideColImpl() const noexcept { return _strideCol.Get(); }
		[[nodiscard]] constexpr std::size_t StrideSliceImpl() const noexcept { return _strideSlice.Get(); }

		[[no_unique_address]] detail::ExtentStorage<RowsT> _nRows {};
		[[no_unique_address]] detail::ExtentStorage<ColsT> _nCols {};
		[[no_unique_address]] detail::ExtentStorage<SlicesT> _nSlices {};
		[[no_unique_address]] detail::ExtentStorage<StrideRowT> _strideRow { []() constexpr
																			 {
																				 if constexpr (StrideRowT == Dynamic)
																					 return detail::ExtentStorage<Dynamic> { 1 };
																				 else
																					 return detail::ExtentStorage<StrideRowT> {};
																			 }() };
		[[no_unique_address]] detail::ExtentStorage<StrideColT> _strideCol { []() constexpr
																			 {
																				 if constexpr (StrideColT == Dynamic)
																					 return detail::ExtentStorage<Dynamic> { 1 };
																				 else
																					 return detail::ExtentStorage<StrideColT> {};
																			 }() };
		[[no_unique_address]] detail::ExtentStorage<StrideSliceT> _strideSlice { []() constexpr
																				 {
																					 if constexpr (StrideSliceT == Dynamic)
																						 return detail::ExtentStorage<Dynamic> { 1 };
																					 else
																						 return detail::ExtentStorage<StrideSliceT> {};
																				 }() };
		T* _data = nullptr;
	};
}	 // namespace la
