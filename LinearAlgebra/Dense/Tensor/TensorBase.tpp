
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <type_traits>

namespace la
{
	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr TensorView<T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::View() noexcept
		requires IsMutable
	{
		return TensorView<ValueType, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>(Data(), Rows(), Cols(), Slices(), StrideRow(),
																													 StrideCol(), StrideSlice());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr TensorView<const std::remove_const_t<T>, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::View() const noexcept
	{
		return TensorView<const ScalarType, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>(Data(), Rows(), Cols(), Slices(), StrideRow(),
																															StrideCol(), StrideSlice());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr TensorView<const std::remove_const_t<T>, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ConstView() const noexcept
	{
		return View();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr TensorView<T, DomainT, LayoutT, Dynamic, Dynamic, Dynamic, StrideRowT, StrideColT, StrideSliceT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::SubTensor(
		const std::size_t rowStart, const std::size_t nRows, const std::size_t colStart, const std::size_t nCols, const std::size_t sliceStart,
		const std::size_t nSlices) noexcept
		requires IsMutable
	{
		LA_ASSUME(rowStart + nRows <= Rows());
		LA_ASSUME(colStart + nCols <= Cols());
		LA_ASSUME(sliceStart + nSlices <= Slices());
		return TensorView<ValueType, DomainT, LayoutT, Dynamic, Dynamic, Dynamic, StrideRowT, StrideColT, StrideSliceT>(
			Data() + rowStart * StrideRow() + colStart * StrideCol() + sliceStart * StrideSlice(), nRows, nCols, nSlices, StrideRow(), StrideCol(), StrideSlice());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr TensorView<const std::remove_const_t<T>, DomainT, LayoutT, Dynamic, Dynamic, Dynamic, StrideRowT, StrideColT, StrideSliceT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::SubTensor(
		const std::size_t rowStart, const std::size_t nRows, const std::size_t colStart, const std::size_t nCols, const std::size_t sliceStart,
		const std::size_t nSlices) const noexcept
	{
		LA_ASSUME(rowStart + nRows <= Rows());
		LA_ASSUME(colStart + nCols <= Cols());
		LA_ASSUME(sliceStart + nSlices <= Slices());
		return TensorView<const ScalarType, DomainT, LayoutT, Dynamic, Dynamic, Dynamic, StrideRowT, StrideColT, StrideSliceT>(
			Data() + rowStart * StrideRow() + colStart * StrideCol() + sliceStart * StrideSlice(), nRows, nCols, nSlices, StrideRow(), StrideCol(), StrideSlice());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr DenseMatrixView<T, DomainT, TensorLayoutTraits<LayoutT>::SliceMatrixLayout, RowsT, ColsT, StrideRowT, StrideColT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::Slice(const std::size_t slice) noexcept
		requires IsMutable
	{
		LA_ASSUME(slice < Slices());
		return DenseMatrixView<ValueType, DomainT, SliceMatrixLayout, RowsT, ColsT, StrideRowT, StrideColT>(Data() + slice * StrideSlice(), Rows(), Cols(), StrideRow(),
																											   StrideCol());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr DenseMatrixView<const std::remove_const_t<T>, DomainT, TensorLayoutTraits<LayoutT>::SliceMatrixLayout, RowsT, ColsT, StrideRowT, StrideColT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::Slice(const std::size_t slice) const noexcept
	{
		LA_ASSUME(slice < Slices());
		return DenseMatrixView<const ScalarType, DomainT, SliceMatrixLayout, RowsT, ColsT, StrideRowT, StrideColT>(Data() + slice * StrideSlice(), Rows(), Cols(), StrideRow(),
																													 StrideCol());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr DenseMatrixView<T, DomainT, MatrixLayout::ColumnMajor, RowsT, SlicesT, StrideRowT, StrideSliceT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ColSlice(const std::size_t col) noexcept
		requires IsMutable
	{
		LA_ASSUME(col < Cols());
		return DenseMatrixView<ValueType, DomainT, MatrixLayout::ColumnMajor, RowsT, SlicesT, StrideRowT, StrideSliceT>(Data() + col * StrideCol(), Rows(), Slices(),
																														  StrideRow(), StrideSlice());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr DenseMatrixView<const std::remove_const_t<T>, DomainT, MatrixLayout::ColumnMajor, RowsT, SlicesT, StrideRowT, StrideSliceT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ColSlice(const std::size_t col) const noexcept
	{
		LA_ASSUME(col < Cols());
		return DenseMatrixView<const ScalarType, DomainT, MatrixLayout::ColumnMajor, RowsT, SlicesT, StrideRowT, StrideSliceT>(Data() + col * StrideCol(), Rows(), Slices(),
																																 StrideRow(), StrideSlice());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr DenseMatrixView<T, DomainT, MatrixLayout::ColumnMajor, ColsT, SlicesT, StrideColT, StrideSliceT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::RowSlice(const std::size_t row) noexcept
		requires IsMutable
	{
		LA_ASSUME(row < Rows());
		return DenseMatrixView<ValueType, DomainT, MatrixLayout::ColumnMajor, ColsT, SlicesT, StrideColT, StrideSliceT>(Data() + row * StrideRow(), Cols(), Slices(),
																														  StrideCol(), StrideSlice());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr DenseMatrixView<const std::remove_const_t<T>, DomainT, MatrixLayout::ColumnMajor, ColsT, SlicesT, StrideColT, StrideSliceT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::RowSlice(const std::size_t row) const noexcept
	{
		LA_ASSUME(row < Rows());
		return DenseMatrixView<const ScalarType, DomainT, MatrixLayout::ColumnMajor, ColsT, SlicesT, StrideColT, StrideSliceT>(Data() + row * StrideRow(), Cols(), Slices(),
																																 StrideCol(), StrideSlice());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr VectorView<T, DomainT, RowsT, StrideRowT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::FiberRow(const std::size_t col,
																													   const std::size_t slice) noexcept
		requires IsMutable
	{
		LA_ASSUME(col < Cols());
		LA_ASSUME(slice < Slices());
		return VectorView<ValueType, DomainT, RowsT, StrideRowT>(Data() + col * StrideCol() + slice * StrideSlice(), Rows(), StrideRow());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr VectorView<const std::remove_const_t<T>, DomainT, RowsT, StrideRowT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::FiberRow(const std::size_t col,
																													   const std::size_t slice) const noexcept
	{
		LA_ASSUME(col < Cols());
		LA_ASSUME(slice < Slices());
		return VectorView<const ScalarType, DomainT, RowsT, StrideRowT>(Data() + col * StrideCol() + slice * StrideSlice(), Rows(), StrideRow());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr VectorView<T, DomainT, ColsT, StrideColT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::FiberCol(const std::size_t row,
																													   const std::size_t slice) noexcept
		requires IsMutable
	{
		LA_ASSUME(row < Rows());
		LA_ASSUME(slice < Slices());
		return VectorView<ValueType, DomainT, ColsT, StrideColT>(Data() + row * StrideRow() + slice * StrideSlice(), Cols(), StrideCol());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr VectorView<const std::remove_const_t<T>, DomainT, ColsT, StrideColT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::FiberCol(const std::size_t row,
																													   const std::size_t slice) const noexcept
	{
		LA_ASSUME(row < Rows());
		LA_ASSUME(slice < Slices());
		return VectorView<const ScalarType, DomainT, ColsT, StrideColT>(Data() + row * StrideRow() + slice * StrideSlice(), Cols(), StrideCol());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr VectorView<T, DomainT, SlicesT, StrideSliceT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::FiberSlice(const std::size_t row,
																														 const std::size_t col) noexcept
		requires IsMutable
	{
		LA_ASSUME(row < Rows());
		LA_ASSUME(col < Cols());
		return VectorView<ValueType, DomainT, SlicesT, StrideSliceT>(Data() + row * StrideRow() + col * StrideCol(), Slices(), StrideSlice());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr VectorView<const std::remove_const_t<T>, DomainT, SlicesT, StrideSliceT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::FiberSlice(const std::size_t row,
																														 const std::size_t col) const noexcept
	{
		LA_ASSUME(row < Rows());
		LA_ASSUME(col < Cols());
		return VectorView<const ScalarType, DomainT, SlicesT, StrideSliceT>(Data() + row * StrideRow() + col * StrideCol(), Slices(), StrideSlice());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr VectorView<T, DomainT, Dynamic, 1> TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::AsVector() noexcept
		requires IsMutable
	{
		LA_ASSUME(IsContiguous());
		return VectorView<ValueType, DomainT, Dynamic, 1>(Data(), Size(), 1);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr VectorView<const std::remove_const_t<T>, DomainT, Dynamic, 1>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::AsVector() const noexcept
	{
		LA_ASSUME(IsContiguous());
		return VectorView<const ScalarType, DomainT, Dynamic, 1>(Data(), Size(), 1);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorLayout TargetLayoutT>
	Tensor<std::remove_const_t<T>, DomainT, TargetLayoutT, RowsT, ColsT, SlicesT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ToLayout() const noexcept
	{
		Tensor<ScalarType, DomainT, TargetLayoutT, RowsT, ColsT, SlicesT> out(Rows(), Cols(), Slices());
		out.CopyFrom(*this);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	std::vector<typename TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ScalarType>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::Get() const noexcept
	{
		std::vector<ScalarType> ret;
		if (Empty())
			return ret;

		if (IsContiguous())
		{
			ret.resize(Size());
			if constexpr (OnHost<DomainT>())
				la::host::kernel::Copy(ret.data(), Data(), Size());
			else
				LA_CUDA_CHECK(la::routines::cuda::Copy(ret.data(), Data(), Size()));
			return ret;
		}

		ret.resize(Size());
		constexpr auto order = TensorLayoutTraits<LayoutT>::Order;
		if constexpr (order[2] == 2)
		{
			const std::size_t sliceElems = Rows() * Cols();
			for (std::size_t k = 0; k < Slices(); ++k)
			{
				const auto sliceHost = Slice(k).Get();
				host::kernel::Copy(ret.data() + k * sliceElems, sliceHost.data(), sliceElems);
			}
		}
		else if constexpr (order[2] == 1)
		{
			const std::size_t sliceElems = Rows() * Slices();
			for (std::size_t j = 0; j < Cols(); ++j)
			{
				const auto sliceHost = ColSlice(j).Get();
				host::kernel::Copy(ret.data() + j * sliceElems, sliceHost.data(), sliceElems);
			}
		}
		else
		{
			const std::size_t sliceElems = Cols() * Slices();
			for (std::size_t i = 0; i < Rows(); ++i)
			{
				const auto sliceHost = RowSlice(i).Get();
				host::kernel::Copy(ret.data() + i * sliceElems, sliceHost.data(), sliceElems);
			}
		}
		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorExpression OtherTenT>
	constexpr DerivedT& TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::CopyFrom(const OtherTenT& rhs) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherTenT>;
		static_assert(OtherType::DomainValue == DomainT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		LA_ASSUME(Rows() == rhs.Rows());
		LA_ASSUME(Cols() == rhs.Cols());
		LA_ASSUME(Slices() == rhs.Slices());

		if (Empty())
			return Self();

		if constexpr (OtherType::Layout == LayoutT)
		{
			if constexpr (!DerivedT::IsView && !OtherType::Derived::IsView)
			{
				if (PaddedRows() == rhs.PaddedRows() && PaddedCols() == rhs.PaddedCols() && PaddedSlices() == rhs.PaddedSlices())
				{
					VectorView<ValueType, DomainT, Dynamic, 1> dstView(Data(), PaddedSize(), 1);
					const VectorView<const ScalarType, DomainT, Dynamic, 1> srcView(rhs.Data(), rhs.PaddedSize(), 1);
					la::Copy(dstView, srcView);
					return Self();
				}
			}
			if (IsContiguous() && rhs.IsContiguous())
			{
				if constexpr (OnHost<DomainT>())
					la::host::kernel::Copy(Data(), rhs.Data(), Size());
				else
					LA_CUDA_CHECK(la::routines::cuda::Copy(Data(), rhs.Data(), Size()));
				return Self();
			}
		}

		for (std::size_t k = 0; k < Slices(); ++k)
			Slice(k).CopyFrom(rhs.Slice(k));
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr DerivedT&
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::CopyFrom(const std::vector<ScalarType>& rhs) noexcept
		requires IsMutable
	{
		LA_ASSUME(Size() == rhs.size());
		if (Empty())
			return Self();
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::host::kernel::Copy(Data(), rhs.data(), Size());
			else
				LA_CUDA_CHECK(la::routines::cuda::Copy(Data(), rhs.data(), Size()));
			return Self();
		}
		if constexpr (LayoutT == TensorLayout::RowColSlice)
		{
			for (std::size_t k = 0; k < Slices(); ++k)
			{
				auto slice = Slice(k);
				for (std::size_t j = 0; j < Cols(); ++j)
				{
					if constexpr (OnHost<DomainT>())
						la::host::kernel::Copy(slice.Column(j).Data(), rhs.data() + (k * Cols() + j) * Rows(), Rows());
					else
						LA_CUDA_CHECK(la::routines::cuda::Copy(slice.Column(j).Data(), rhs.data() + (k * Cols() + j) * Rows(), Rows()));
				}
			}
		}
		else
		{
			const std::size_t sliceElems = Rows() * Cols();
			for (std::size_t k = 0; k < Slices(); ++k)
			{
				const auto begin = rhs.begin() + static_cast<std::ptrdiff_t>(k * sliceElems);
				Slice(k).CopyFrom(std::vector<ScalarType>(begin, begin + static_cast<std::ptrdiff_t>(sliceElems)));
			}
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr DerivedT& TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::Fill(const ScalarType value) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();
		if constexpr (!DerivedT::IsView)
		{
			VectorView<ValueType, DomainT, Dynamic, 1> flatView(Data(), PaddedSize(), 1);
			flatView.Fill(value);
			ZeroPadding();
			return Self();
		}
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::host::kernel::Fill(Data(), value, Size());
			else
				LA_CUDA_CHECK(la::routines::cuda::Fill(Data(), value, Size()));
			return Self();
		}
		for (std::size_t k = 0; k < Slices(); ++k)
			Slice(k).Fill(value);
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr DerivedT& TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ZeroPadding() noexcept
		requires IsMutable
	{
		if (!IsPadded() || Data() == nullptr)
			return Self();

		constexpr auto order = LayoutTraits::Order;
		const auto dims = LogicalDimsArray();
		const std::array<std::size_t, 3> paddedDims { PaddedRows(), PaddedCols(), PaddedSlices() };
		const auto strides = StridesArray();
		const std::size_t ax0 = order[0];
		const std::size_t ax1 = order[1];
		const std::size_t ax2 = order[2];

		const auto zeroRange = [&](const std::size_t offset, const std::size_t count) noexcept
		{
			if constexpr (OnHost<DomainT>())
				la::host::kernel::Zero(Data() + offset, count);
			else
				LA_CUDA_CHECK(la::routines::cuda::Zero(Data() + offset, count));
		};

		for (std::size_t i2 = 0; i2 < paddedDims[ax2]; ++i2)
		{
			if (i2 >= dims[ax2])
			{
				zeroRange(i2 * strides[ax2], (paddedDims[ax2] - i2) * strides[ax2]);
				break;
			}
			for (std::size_t i1 = 0; i1 < paddedDims[ax1]; ++i1)
			{
				if (i1 >= dims[ax1])
				{
					zeroRange(i2 * strides[ax2] + i1 * strides[ax1], (paddedDims[ax1] - i1) * strides[ax1]);
					break;
				}
				if (paddedDims[ax0] > dims[ax0])
					zeroRange(i2 * strides[ax2] + i1 * strides[ax1] + dims[ax0] * strides[ax0], paddedDims[ax0] - dims[ax0]);
			}
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr DerivedT& TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::Reciprocal() noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::host::kernel::Reciprocal(Data(), Size());
			else
				LA_CUDA_CHECK(la::routines::cuda::Reciprocal(Data(), Size()));
			return Self();
		}
		for (std::size_t k = 0; k < Slices(); ++k)
			Slice(k).Reciprocal();
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	constexpr DerivedT& TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::LinSpace(const ScalarType x0,
																																			  const ScalarType x1) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::host::kernel::LinSpace(Data(), x0, x1, Size());
			else
				LA_CUDA_CHECK(la::routines::cuda::LinSpace(Data(), x0, x1, Size()));
			return Self();
		}
		const auto n = Size();
		if (n == 1)
		{
			Fill(x0);
			return Self();
		}
		const std::size_t sliceElems = Rows() * Cols();
		const ScalarType step = (x1 - x0) / static_cast<ScalarType>(n - 1);
		for (std::size_t k = 0; k < Slices(); ++k)
		{
			const ScalarType sliceX0 = x0 + static_cast<ScalarType>(k * sliceElems) * step;
			const ScalarType sliceX1 = x0 + static_cast<ScalarType>(k * sliceElems + sliceElems - 1) * step;
			Slice(k).LinSpace(sliceX0, sliceX1);
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<MatrixExpression MatT>
	void TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::SetSlice(const MatT& mat,
																															 const std::size_t slice) noexcept
		requires IsMutable
	{
		Slice(slice).CopyFrom(mat);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<VectorExpression VecT>
	void TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::SetColumn(const VecT& columnVector,
																															  const std::size_t column,
																															  const std::size_t slice) noexcept
		requires IsMutable
	{
		FiberRow(column, slice).CopyFrom(columnVector);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorExpression OtherTenT>
	auto TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::Add(const OtherTenT& rhs,
																													   const ScalarType alpha) const noexcept
	{
		Tensor<ScalarType, DomainT, LayoutT> out(*this);
		out.AddEqual(rhs, alpha);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorExpression OtherTenT>
	DerivedT& TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::AddEqual(const OtherTenT& rhs,
																																 const ScalarType alpha) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherTenT>;
		LA_ASSUME(Rows() == rhs.Rows());
		LA_ASSUME(Cols() == rhs.Cols());
		LA_ASSUME(Slices() == rhs.Slices());
		if (Empty())
			return Self();

		if constexpr (OtherType::Layout == LayoutT)
		{
			if constexpr (!DerivedT::IsView && !OtherType::Derived::IsView)
			{
				if (PaddedRows() == rhs.PaddedRows() && PaddedCols() == rhs.PaddedCols() && PaddedSlices() == rhs.PaddedSlices())
				{
					VectorView<ValueType, DomainT, Dynamic, 1> dstView(Data(), PaddedSize(), 1);
					const VectorView<const ScalarType, DomainT, Dynamic, 1> srcView(rhs.Data(), rhs.PaddedSize(), 1);
					la::ScaledMultiplyAddEqual(dstView, srcView, alpha);
					return Self();
				}
			}
			if (IsContiguous() && rhs.IsContiguous())
			{
				VectorView<ValueType, DomainT, Dynamic, 1> dstView(Data(), Size(), 1);
				const VectorView<const ScalarType, DomainT, Dynamic, 1> srcView(rhs.Data(), rhs.Size(), 1);
				la::ScaledMultiplyAddEqual(dstView, srcView, alpha);
				return Self();
			}
		}
		for (std::size_t k = 0; k < Slices(); ++k)
			Slice(k).AddEqual(rhs.Slice(k), MatrixOperation::None, MatrixOperation::None, ScalarType(1), alpha);
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	DerivedT& TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::Scale(const ScalarType alpha) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();
		if constexpr (!DerivedT::IsView)
		{
			VectorView<ValueType, DomainT, Dynamic, 1> flatView(Data(), PaddedSize(), 1);
			la::Scale(flatView, alpha);
			return Self();
		}
		if (IsContiguous())
		{
			VectorView<ValueType, DomainT, Dynamic, 1> flatView(Data(), Size(), 1);
			la::Scale(flatView, alpha);
			return Self();
		}
		for (std::size_t k = 0; k < Slices(); ++k)
			Slice(k).Scale(alpha);
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorExpression OtherTenT>
	DerivedT& TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ElementWiseProduct(
		const OtherTenT& rhs, const ScalarType alpha) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherTenT>;
		LA_ASSUME(Rows() == rhs.Rows());
		LA_ASSUME(Cols() == rhs.Cols());
		LA_ASSUME(Slices() == rhs.Slices());
		if (Empty())
			return Self();
		if constexpr (OtherType::Layout == LayoutT)
		{
			if constexpr (!DerivedT::IsView && !OtherType::Derived::IsView)
			{
				if (PaddedRows() == rhs.PaddedRows() && PaddedCols() == rhs.PaddedCols() && PaddedSlices() == rhs.PaddedSlices())
				{
					VectorView<ValueType, DomainT, Dynamic, 1> dstView(Data(), PaddedSize(), 1);
					const VectorView<const ScalarType, DomainT, Dynamic, 1> srcView(rhs.Data(), rhs.PaddedSize(), 1);
					dstView.ElementWiseProduct(srcView, alpha);
					return Self();
				}
			}
			if (IsContiguous() && rhs.IsContiguous())
			{
				if constexpr (OnHost<DomainT>())
					la::host::kernel::HadamardProduct(Data(), rhs.Data(), alpha, Size());
				else
					LA_CUDA_CHECK(la::routines::cuda::HadamardProduct(Data(), rhs.Data(), Size(), alpha));
				return Self();
			}
		}
		for (std::size_t k = 0; k < Slices(); ++k)
			Slice(k).ElementWiseProduct(rhs.Slice(k), alpha);
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	typename TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ScalarType
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::EuclideanNorm() const noexcept
	{
		if (Empty())
			return ScalarType(0);
		if constexpr (!DerivedT::IsView)
		{
			const VectorView<const ScalarType, DomainT, Dynamic, 1> flatView(Data(), PaddedSize(), 1);
			return la::EuclideanNorm(flatView);
		}
		if (IsContiguous())
		{
			const VectorView<const ScalarType, DomainT, Dynamic, 1> flatView(Data(), Size(), 1);
			return la::EuclideanNorm(flatView);
		}
		const Tensor<ScalarType, DomainT, LayoutT> tmp(*this);
		return tmp.EuclideanNorm();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<MatrixExpression MatAT, MatrixExpression MatBT>
	void TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::BatchedKroneckerProduct(
		Tensor<ScalarType, DomainT, TensorLayout::RowColSlice>& out, const MatAT& lhs, const MatBT& rhs, const ScalarType alpha) noexcept
	{
		LA_ASSUME(out.Rows() == lhs.Rows());
		LA_ASSUME(out.Cols() == rhs.Rows());
		LA_ASSUME(out.Slices() == lhs.Cols());
		LA_ASSUME(lhs.Cols() == rhs.Cols());
		if (out.Empty())
			return;
		if (out.IsContiguous() && lhs.IsContiguous() && rhs.IsContiguous() && std::remove_cvref_t<MatAT>::Layout == MatrixLayout::ColumnMajor
			&& std::remove_cvref_t<MatBT>::Layout == MatrixLayout::ColumnMajor)	 // LCOV_EXCL_LINE
		{
			if constexpr (OnHost<DomainT>())
				la::host::kernel::BatchedTransposedKroneckerProduct(out.Data(), out.Rows(), out.Cols(), out.Slices(), out.StrideCol(), out.StrideCol() * out.Cols(),
																			 lhs.Data(), lhs.LeadingDimension(), rhs.Data(), rhs.LeadingDimension(), alpha);
			else
				LA_CUDA_CHECK(la::routines::cuda::BatchedTransposedKroneckerProduct(out.Data(), out.Rows(), out.Cols(), out.Slices(), out.StrideCol(), lhs.Data(),
																			   lhs.LeadingDimension(), rhs.Data(), rhs.LeadingDimension(), alpha));
			return;
		}
		for (std::size_t k = 0; k < out.Slices(); ++k)
		{
			auto slice = out.Slice(k);
			DenseMatrix<ScalarType, DomainT, MatrixLayout::ColumnMajor>::KroneckerProduct(slice, lhs.Column(k), rhs.Column(k), alpha);
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	DenseMatrix<std::remove_const_t<T>, DomainT, MatrixLayout::ColumnMajor>
		TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::SliceWiseSum() const noexcept
	{
		DenseMatrix<ScalarType, DomainT, MatrixLayout::ColumnMajor> out(Rows(), Cols(), ScalarType(0));
		SliceWiseSum(out);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<MatrixExpression OutMatT>
	void TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::SliceWiseSum(OutMatT& out) const noexcept
		requires std::remove_cvref_t<OutMatT>::IsMutable
	{
		LA_ASSUME(out.Rows() == Rows());
		LA_ASSUME(out.Cols() == Cols());
		if (Empty())
			return;
		if constexpr (LayoutT == TensorLayout::RowColSlice && std::remove_cvref_t<OutMatT>::Layout == MatrixLayout::ColumnMajor)
		{
			if (IsContiguous() && out.IsContiguous())
			{
				const Vector<ScalarType, DomainT> ones(Slices(), ScalarType(1));
				VectorView<ScalarType, DomainT, Dynamic, 1> outFlat(out.Data(), Rows() * Cols(), 1);
				const DenseMatrixView<const ScalarType, DomainT, MatrixLayout::ColumnMajor> matView(Data(), Rows() * Cols(), Slices(), 1, Rows() * Cols());
				la::Dot(outFlat, matView, ones);
				return;
			}
		}
		out.Fill(ScalarType(0));
		for (std::size_t k = 0; k < Slices(); ++k)
			out.AddEqual(Slice(k), MatrixOperation::None, MatrixOperation::None, ScalarType(1), ScalarType(1));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorExpression OtherTenT>
	Tensor<std::remove_const_t<T>, DomainT, TensorLayout::RowColSlice>
		TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::BatchedMultiply(
			const OtherTenT& rhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const ScalarType alpha,
			const ScalarType beta) const noexcept
	{
		const std::size_t outRows = lhsOperation == MatrixOperation::None ? Rows() : Cols();
		const std::size_t outCols = rhsOperation == MatrixOperation::None ? rhs.Cols() : rhs.Rows();
		const std::size_t outSlices = std::max(Slices(), rhs.Slices());
		Tensor<ScalarType, DomainT, TensorLayout::RowColSlice> out(outRows, outCols, outSlices, ScalarType(0));
		BatchedMultiply(out, rhs, lhsOperation, rhsOperation, alpha, beta);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorExpression OutTenT, TensorExpression OtherTenT>
	void TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::BatchedMultiply(
		OutTenT& out, const OtherTenT& rhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const ScalarType alpha,
		const ScalarType beta) const noexcept
		requires std::remove_cvref_t<OutTenT>::IsMutable
	{
		if (Empty() || rhs.Empty())
			return;
		if constexpr (LayoutT == TensorLayout::RowColSlice && std::remove_cvref_t<OtherTenT>::Layout == TensorLayout::RowColSlice
					  && std::remove_cvref_t<OutTenT>::Layout == TensorLayout::RowColSlice)
		{
			if (IsContiguous() && rhs.IsContiguous() && out.IsContiguous())
			{
				const std::size_t strideB = Slices() == 1 ? 0 : Rows() * Cols();
				const std::size_t strideC = rhs.Slices() == 1 ? 0 : rhs.Rows() * rhs.Cols();
				const std::size_t kDim = lhsOperation == MatrixOperation::None ? Cols() : Rows();
				if constexpr (OnHost<DomainT>())
					la::host::kernel::BatchedMultiply(out.Data(), out.StrideCol(), out.StrideSlice(), Data(), StrideCol(), strideB, rhs.Data(), rhs.StrideCol(), strideC,
																 out.Rows(), out.Cols(), kDim, out.Slices(), lhsOperation, rhsOperation, alpha, beta);
				else
					LA_CUDA_CHECK(la::routines::cuda::BatchedMultiply(out.Data(), out.StrideCol(), out.StrideSlice(), Data(), StrideCol(), strideB, rhs.Data(), rhs.StrideCol(),
																   strideC, out.Rows(), out.Cols(), kDim, out.Slices(), lhsOperation, rhsOperation, alpha, beta));
				return;
			}
		}
		for (std::size_t k = 0; k < out.Slices(); ++k)
		{
			const std::size_t lk = (Slices() == 1) ? 0 : k;
			const std::size_t rk = (rhs.Slices() == 1) ? 0 : k;
			auto outSlice = out.Slice(k);
			Slice(lk).Multiply(outSlice, rhs.Slice(rk), lhsOperation, rhsOperation, alpha, beta);
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<MatrixExpression MatT>
	Tensor<std::remove_const_t<T>, DomainT, TensorLayout::RowColSlice>
		TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::BatchedMultiply(
			const MatT& rhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const ScalarType alpha, const ScalarType beta) const noexcept
	{
		const std::size_t outRows = lhsOperation == MatrixOperation::None ? Rows() : Cols();
		const std::size_t outCols = rhsOperation == MatrixOperation::None ? rhs.Cols() : rhs.Rows();
		Tensor<ScalarType, DomainT, TensorLayout::RowColSlice> out(outRows, outCols, Slices(), ScalarType(0));
		BatchedMultiply(out, rhs, lhsOperation, rhsOperation, alpha, beta);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorExpression OutTenT, MatrixExpression MatT>
	void TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::BatchedMultiply(
		OutTenT& out, const MatT& rhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const ScalarType alpha,
		const ScalarType beta) const noexcept
		requires std::remove_cvref_t<OutTenT>::IsMutable
	{
		if (Empty() || rhs.Empty())
			return;
		for (std::size_t k = 0; k < out.Slices(); ++k)
		{
			const std::size_t lk = (Slices() == 1) ? 0 : k;
			auto outSlice = out.Slice(k);
			Slice(lk).Multiply(outSlice, rhs, lhsOperation, rhsOperation, alpha, beta);
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<MatrixExpression MatT>
	DenseMatrix<std::remove_const_t<T>, DomainT, MatrixLayout::ColumnMajor>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::BatchedDot(const MatT& rhs,
																															const MatrixOperation lhsOperation,
																															const ScalarType alpha,
																															const ScalarType beta) const noexcept
	{
		const std::size_t outRows = lhsOperation == MatrixOperation::None ? Rows() : Cols();
		DenseMatrix<ScalarType, DomainT, MatrixLayout::ColumnMajor> out(outRows, Slices(), ScalarType(0));
		BatchedDot(out, rhs, lhsOperation, alpha, beta);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<MatrixExpression OutMatT, MatrixExpression MatT>
	void TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::BatchedDot(OutMatT& out, const MatT& rhs,
																															  const MatrixOperation lhsOperation,
																															  const ScalarType alpha,
																															  const ScalarType beta) const noexcept
		requires std::remove_cvref_t<OutMatT>::IsMutable
	{
		if (Empty() || rhs.Empty())
			return;
		if constexpr (LayoutT == TensorLayout::RowColSlice && std::remove_cvref_t<MatT>::Layout == MatrixLayout::ColumnMajor
					  && std::remove_cvref_t<OutMatT>::Layout == MatrixLayout::ColumnMajor)
		{
			if (IsContiguous() && rhs.IsContiguous() && out.IsContiguous())
			{
				const std::size_t strideB = Slices() == 1 ? 0 : Rows() * Cols();
				const std::size_t strideC = rhs.Cols() == 1 ? 0 : rhs.Rows();
				if constexpr (OnHost<DomainT>())
					la::host::kernel::BatchedDot(out.Data(), out.LeadingDimension(), Data(), StrideCol(), strideB, rhs.Data(), strideC, Rows(), Cols(), Slices(),
															lhsOperation, alpha, beta);
				else
					LA_CUDA_CHECK(la::routines::cuda::BatchedDot(out.Data(), out.LeadingDimension(), Data(), StrideCol(), strideB, rhs.Data(), strideC, Rows(), Cols(), Slices(),
															  lhsOperation, alpha, beta));
				return;
			}
		}
		for (std::size_t k = 0; k < Slices(); ++k)
		{
			const std::size_t rk = (rhs.Cols() == 1) ? 0 : k;
			auto outCol = out.Column(k);
			Slice(k).Dot(outCol, rhs.Column(rk), lhsOperation, alpha, beta);
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<VectorExpression VecT>
	DenseMatrix<std::remove_const_t<T>, DomainT, MatrixLayout::ColumnMajor>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::BatchedDot(const VecT& rhs,
																															const MatrixOperation lhsOperation,
																															const ScalarType alpha,
																															const ScalarType beta) const noexcept
	{
		return BatchedDot(rhs.AsMatrix(), lhsOperation, alpha, beta);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<MatrixExpression OutMatT, VectorExpression VecT>
	void TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::BatchedDot(OutMatT& out, const VecT& rhs,
																															  const MatrixOperation lhsOperation,
																															  const ScalarType alpha,
																															  const ScalarType beta) const noexcept
		requires std::remove_cvref_t<OutMatT>::IsMutable
	{
		BatchedDot(out, rhs.AsMatrix(), lhsOperation, alpha, beta);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	DerivedT& TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::RandomUniform(const unsigned seed) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::RandUniform(Data(), Size(), seed);
			else
				LA_CUDA_CHECK(la::routines::cuda::RandUniform(Data(), Size(), seed));
			return Self();
		}
		for (std::size_t k = 0; k < Slices(); ++k)
			Slice(k).RandomUniform(seed + static_cast<unsigned>(k));
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	DerivedT& TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::RandomGaussian(const unsigned seed) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::RandNormal(Data(), Size(), seed);
			else
				LA_CUDA_CHECK(la::routines::cuda::RandNormal(Data(), Size(), seed));
			return Self();
		}
		for (std::size_t k = 0; k < Slices(); ++k)
			Slice(k).RandomGaussian(seed + static_cast<unsigned>(k));
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	int TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::AbsoluteMinimumIndex() const noexcept
	{
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				return la::host::kernel::AbsoluteMinimumIndex(Data(), Size());
			else
				{
					int res = -1;
					LA_CUDA_CHECK(la::routines::cuda::ArgAbsMin(res, Data(), Size()));
					return res;
				}
		}
		const auto hostVals = Get();
		LA_ASSUME(!hostVals.empty());
		std::size_t bestIdx = 0;
		auto bestVal = std::abs(hostVals[0]);
		for (std::size_t i = 1; i < hostVals.size(); ++i)
		{
			const auto v = std::abs(hostVals[i]);
			if (v < bestVal)
			{
				bestVal = v;
				bestIdx = i;
			}
		}
		return static_cast<int>(bestIdx);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	int TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::AbsoluteMaximumIndex() const noexcept
	{
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				return la::host::kernel::AbsoluteMaximumIndex(Data(), Size());
			else
				{
					int res = -1;
					LA_CUDA_CHECK(la::routines::cuda::ArgAbsMax(res, Data(), Size()));
					return res;
				}
		}
		const auto hostVals = Get();
		LA_ASSUME(!hostVals.empty());
		std::size_t bestIdx = 0;
		auto bestVal = std::abs(hostVals[0]);
		for (std::size_t i = 1; i < hostVals.size(); ++i)
		{
			const auto v = std::abs(hostVals[i]);
			if (v > bestVal)
			{
				bestVal = v;
				bestIdx = i;
			}
		}
		return static_cast<int>(bestIdx);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	typename TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ScalarType
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::AbsoluteMinimum() const noexcept
	{
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				return la::host::kernel::AbsoluteMinimum(Data(), Size());
			else
				{
					ScalarType res {};
					LA_CUDA_CHECK(la::routines::cuda::AbsMin(res, Data(), Size()));
					return res;
				}
		}
		LA_ASSUME(!Empty());
		ScalarType best = Slice(0).AbsoluteMinimum();
		for (std::size_t k = 1; k < Slices(); ++k)
			best = std::min(best, Slice(k).AbsoluteMinimum());
		return best;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	typename TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ScalarType
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::AbsoluteMaximum() const noexcept
	{
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				return la::host::kernel::AbsoluteMaximum(Data(), Size());
			else
				{
					ScalarType res {};
					LA_CUDA_CHECK(la::routines::cuda::AbsMax(res, Data(), Size()));
					return res;
				}
		}
		LA_ASSUME(!Empty());
		ScalarType best = Slice(0).AbsoluteMaximum();
		for (std::size_t k = 1; k < Slices(); ++k)
			best = std::max(best, Slice(k).AbsoluteMaximum());
		return best;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	typename TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ScalarType
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::Minimum() const noexcept
	{
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				return la::host::kernel::Minimum(Data(), Size());
			else
				{
					ScalarType res {};
					LA_CUDA_CHECK(la::routines::cuda::Min(res, Data(), Size()));
					return res;
				}
		}
		LA_ASSUME(!Empty());
		ScalarType best = Slice(0).Minimum();
		for (std::size_t k = 1; k < Slices(); ++k)
			best = std::min(best, Slice(k).Minimum());
		return best;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	typename TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ScalarType
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::Maximum() const noexcept
	{
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				return la::host::kernel::Maximum(Data(), Size());
			else
				{
					ScalarType res {};
					LA_CUDA_CHECK(la::routines::cuda::Max(res, Data(), Size()));
					return res;
				}
		}
		LA_ASSUME(!Empty());
		ScalarType best = Slice(0).Maximum();
		for (std::size_t k = 1; k < Slices(); ++k)
			best = std::max(best, Slice(k).Maximum());
		return best;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	typename TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ScalarType
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::Sum() const noexcept
	{
		if (Empty())
			return ScalarType(0);
		if constexpr (!DerivedT::IsView)
		{
			const VectorView<const ScalarType, DomainT, Dynamic, 1> flatView(Data(), PaddedSize(), 1);
			return la::Sum(flatView);
		}
		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				return la::host::kernel::Sum(Data(), Size());
			else
				{
					ScalarType res {};
					LA_CUDA_CHECK(la::routines::cuda::Sum(res, Data(), Size()));
					return res;
				}
		}
		ScalarType total(0);	 // LCOV_EXCL_LINE
		for (std::size_t k = 0; k < Slices(); ++k)
			total += Slice(k).Sum();
		return total;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorExpression OtherTenT>
	auto TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::operator+(const OtherTenT& rhs) const noexcept
	{
		return Add(rhs, ScalarType(1));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorExpression OtherTenT>
	auto TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::operator-(const OtherTenT& rhs) const noexcept
	{
		return Add(rhs, ScalarType(-1));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorExpression OtherTenT>
	auto TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::operator%(const OtherTenT& rhs) const noexcept
	{
		Tensor<ScalarType, DomainT, LayoutT, RowsT, ColsT, SlicesT> ret(*this);
		ret.ElementWiseProduct(rhs, ScalarType(1));
		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	Tensor<std::remove_const_t<T>, DomainT, LayoutT, RowsT, ColsT, SlicesT>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::operator*(const ScalarType rhs) const noexcept
	{
		Tensor<ScalarType, DomainT, LayoutT, RowsT, ColsT, SlicesT> ret(*this);
		ret.Scale(rhs);
		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<TensorExpression OtherTenT>
	auto TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::operator*(const OtherTenT& rhs) const noexcept
	{
		return BatchedMultiply(rhs, MatrixOperation::None, MatrixOperation::None, ScalarType(1), ScalarType(0));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<MatrixExpression MatT>
	DenseMatrix<std::remove_const_t<T>, DomainT, MatrixLayout::ColumnMajor>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::operator*(const MatT& rhs) const noexcept
	{
		return BatchedDot(rhs, MatrixOperation::None, ScalarType(1), ScalarType(0));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	template<VectorExpression VecT>
	DenseMatrix<std::remove_const_t<T>, DomainT, MatrixLayout::ColumnMajor>
	TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::operator*(const VecT& rhs) const noexcept
	{
		return BatchedDot(rhs, MatrixOperation::None, ScalarType(1), ScalarType(0));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	void TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::ToBinaryFile(const std::filesystem::path& file,
																																 const bool compressed,
																																 const std::string& mode) const noexcept
	{
		const auto v = Get();
		if (!compressed)
			npypp::Save(file.c_str(), v, { Rows(), Cols(), Slices() }, mode);
		else
			npypp::SaveCompressed(file.c_str(), v, { Rows(), Cols(), Slices() }, mode);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	void TensorBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>::FromBinaryFile(const std::filesystem::path& file,
																																   const bool compressed,
																																   const bool useMemoryMapping) noexcept
		requires IsMutable
	{
		npypp::MultiDimensionalArray<ScalarType> loaded;
		if (!compressed)
			loaded = npypp::LoadFull<ScalarType>(file.c_str(), useMemoryMapping);
		else
			loaded = npypp::LoadCompressedFull<ScalarType>(file.c_str()).begin()->second;

		LA_ASSUME(loaded.shape.size() == 3);
		if constexpr (DerivedT::IsView || RowsT != Dynamic || ColsT != Dynamic || SlicesT != Dynamic)
		{
			LA_ASSUME(Rows() == loaded.shape[0]);
			LA_ASSUME(Cols() == loaded.shape[1]);
			LA_ASSUME(Slices() == loaded.shape[2]);
			CopyFrom(loaded.data);
		}
		else
		{
			Self() = DerivedT(loaded.data, loaded.shape[0], loaded.shape[1], loaded.shape[2]);
		}
	}
}	 // namespace la
