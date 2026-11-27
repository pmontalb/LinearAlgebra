
#pragma once

#include <algorithm>
#include <cassert>
#include <utility>

namespace la
{
	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	void Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::AllocatePadded(
		const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices, const std::size_t paddedRows, const std::size_t paddedCols,
		const std::size_t paddedSlices) noexcept
	{
		assert(paddedRows >= nRows && paddedCols >= nCols && paddedSlices >= nSlices);
		_nRows.Set(nRows);
		_nCols.Set(nCols);
		_nSlices.Set(nSlices);
		_paddedRows.Set(paddedRows);
		_paddedCols.Set(paddedCols);
		_paddedSlices.Set(paddedSlices);

		_strides = ComputeTensorStrides<LayoutT>(paddedRows, paddedCols, paddedSlices);

		const std::size_t totalPaddedElems = paddedRows * paddedCols * paddedSlices;
		if constexpr (UseStaticStorage)
		{
			assert(totalPaddedElems <= StaticCapacity);
			if (totalPaddedElems > 0)
				this->ZeroPadding();
		}
		else
		{
			_storage.Allocate(totalPaddedElems);
			if (totalPaddedElems > 0)
				this->ZeroPadding();
		}
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	void Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::Deallocate() noexcept
	{
		if constexpr (!UseStaticStorage)
			_storage.Deallocate();
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::Tensor() noexcept
	{
		if constexpr (RowsT != Dynamic && ColsT != Dynamic && SlicesT != Dynamic)
			AllocatePadded(RowsT, ColsT, SlicesT, DefaultStaticPaddedRows(), DefaultStaticPaddedCols(), DefaultStaticPaddedSlices());
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::Tensor(const std::size_t nRows, const std::size_t nCols,
																										  const std::size_t nSlices) noexcept
	{
		if constexpr (RowsT != Dynamic)
			assert(nRows == RowsT);
		if constexpr (ColsT != Dynamic)
			assert(nCols == ColsT);
		if constexpr (SlicesT != Dynamic)
			assert(nSlices == SlicesT);
		AllocatePadded(nRows, nCols, nSlices, (PaddedRowsT != Dynamic) ? PaddedRowsT : (nRows == 0 ? std::size_t { 0 } : Padded<PadRowsFast, T, ProviderT>(nRows)),
					   (PaddedColsT != Dynamic) ? PaddedColsT : (nCols == 0 ? std::size_t { 0 } : Padded<PadColsFast, T, ProviderT>(nCols)),
					   (PaddedSlicesT != Dynamic) ? PaddedSlicesT : (nSlices == 0 ? std::size_t { 0 } : Padded<PadSlicesFast, T, ProviderT>(nSlices)));
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::Tensor(const std::size_t nRows, const std::size_t nCols,
																										  const std::size_t nSlices, const T value) noexcept
		: Tensor(nRows, nCols, nSlices)
	{
		this->Fill(value);
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::Tensor(const TensorPaddedShape paddedShape) noexcept
		requires (RowsT != Dynamic && ColsT != Dynamic && SlicesT != Dynamic)
		: Tensor(RowsT, ColsT, SlicesT, paddedShape)
	{
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::Tensor(const std::size_t nRows, const std::size_t nCols,
																										  const std::size_t nSlices,
																										  const TensorPaddedShape paddedShape) noexcept
	{
		AllocatePadded(nRows, nCols, nSlices, paddedShape.rows, paddedShape.cols, paddedShape.slices);
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::Tensor(const std::size_t nRows, const std::size_t nCols,
																										  const std::size_t nSlices, const T value,
																										  const TensorPaddedShape paddedShape) noexcept
		: Tensor(nRows, nCols, nSlices, paddedShape)
	{
		this->Fill(value);
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::Tensor(const Tensor& rhs) noexcept
	{
		AllocatePadded(rhs.Rows(), rhs.Cols(), rhs.Slices(), rhs.PaddedRows(), rhs.PaddedCols(), rhs.PaddedSlices());
		this->CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::Tensor(Tensor&& rhs) noexcept
		: _nRows(rhs._nRows),
		  _nCols(rhs._nCols),
		  _nSlices(rhs._nSlices),
		  _paddedRows(rhs._paddedRows),
		  _paddedCols(rhs._paddedCols),
		  _paddedSlices(rhs._paddedSlices),
		  _strides(rhs._strides),
		  _storage(rhs._storage)
	{
		if constexpr (!UseStaticStorage)
		{
			rhs._storage.ptr = nullptr;
			rhs._strides = { 1, 0, 0 };
		}
		if constexpr (RowsT == Dynamic)
			rhs._nRows.Set(0);
		if constexpr (ColsT == Dynamic)
			rhs._nCols.Set(0);
		if constexpr (SlicesT == Dynamic)
			rhs._nSlices.Set(0);
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	template<TensorExpression OtherTenT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::Tensor(const OtherTenT& rhs) noexcept
	{
		AllocatePadded(rhs.Rows(), rhs.Cols(), rhs.Slices(),
					   (PaddedRowsT != Dynamic) ? PaddedRowsT : (rhs.Rows() == 0 ? std::size_t { 0 } : Padded<PadRowsFast, T, ProviderT>(rhs.Rows())),
					   (PaddedColsT != Dynamic) ? PaddedColsT : (rhs.Cols() == 0 ? std::size_t { 0 } : Padded<PadColsFast, T, ProviderT>(rhs.Cols())),
					   (PaddedSlicesT != Dynamic) ? PaddedSlicesT : (rhs.Slices() == 0 ? std::size_t { 0 } : Padded<PadSlicesFast, T, ProviderT>(rhs.Slices())));
		this->CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::Tensor(const std::vector<T>& rhs, const std::size_t nRows,
																										  const std::size_t nCols, const std::size_t nSlices) noexcept
		: Tensor(nRows, nCols, nSlices)
	{
		this->CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>&
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::operator=(const Tensor& rhs) noexcept
	{
		if (this == &rhs)
			return *this;
		if (this->Rows() != rhs.Rows() || this->Cols() != rhs.Cols() || this->Slices() != rhs.Slices())
		{
			if constexpr (RowsT == Dynamic && ColsT == Dynamic && SlicesT == Dynamic)
			{
				Deallocate();
				AllocatePadded(rhs.Rows(), rhs.Cols(), rhs.Slices(), rhs.Rows() == 0 ? std::size_t { 0 } : Padded<PadRowsFast, T, ProviderT>(rhs.Rows()),
							   rhs.Cols() == 0 ? std::size_t { 0 } : Padded<PadColsFast, T, ProviderT>(rhs.Cols()),
							   rhs.Slices() == 0 ? std::size_t { 0 } : Padded<PadSlicesFast, T, ProviderT>(rhs.Slices()));
			}
			else
				assert(false && "Cannot resize static Tensor");
		}
		this->CopyFrom(rhs);
		return *this;
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>&
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::operator=(Tensor&& rhs) noexcept
	{
		if (this == &rhs)
			return *this;
		Deallocate();
		_nRows = rhs._nRows;
		_nCols = rhs._nCols;
		_nSlices = rhs._nSlices;
		_paddedRows = rhs._paddedRows;
		_paddedCols = rhs._paddedCols;
		_paddedSlices = rhs._paddedSlices;
		_strides = rhs._strides;
		_storage = rhs._storage;
		if constexpr (!UseStaticStorage)
		{
			rhs._storage.ptr = nullptr;
			rhs._strides = { 1, 0, 0 };
		}
		return *this;
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	template<TensorExpression OtherTenT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>&
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::operator=(const OtherTenT& rhs) noexcept
	{
		if (this->Rows() != rhs.Rows() || this->Cols() != rhs.Cols() || this->Slices() != rhs.Slices())
		{
			if constexpr (RowsT == Dynamic && ColsT == Dynamic && SlicesT == Dynamic)
			{
				Deallocate();
				AllocatePadded(rhs.Rows(), rhs.Cols(), rhs.Slices(), rhs.Rows() == 0 ? std::size_t { 0 } : Padded<PadRowsFast, T, ProviderT>(rhs.Rows()),
							   rhs.Cols() == 0 ? std::size_t { 0 } : Padded<PadColsFast, T, ProviderT>(rhs.Cols()),
							   rhs.Slices() == 0 ? std::size_t { 0 } : Padded<PadSlicesFast, T, ProviderT>(rhs.Slices()));
			}
			else
				assert(false && "Cannot resize static Tensor");
		}
		this->CopyFrom(rhs);
		return *this;
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>::~Tensor() noexcept
	{
		Deallocate();
	}

	template<typename DerivedT, typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	std::ostream& operator<<(std::ostream& os,
							 const TensorBase<DerivedT, T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>& ten) noexcept
	{
		for (std::size_t k = 0; k < ten.Slices(); ++k)
		{
			os << "Slice " << k << ":\n";
			os << ten.Slice(k) << "\n";
		}
		return os;
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT>
	constexpr Tensor<T, ProviderT, LayoutT> LinSpace(const T x0, const T x1, const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices) noexcept
	{
		Tensor<T, ProviderT, LayoutT> t(nRows, nCols, nSlices);
		t.LinSpace(x0, x1);
		return t;
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT>
	Tensor<T, ProviderT, LayoutT> RandomUniform(const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices, const unsigned seed) noexcept
	{
		Tensor<T, ProviderT, LayoutT> t(nRows, nCols, nSlices);
		t.RandomUniform(seed);
		return t;
	}

	template<typename T, Provider ProviderT, TensorLayout LayoutT>
	Tensor<T, ProviderT, LayoutT> RandomGaussian(const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices, const unsigned seed) noexcept
	{
		Tensor<T, ProviderT, LayoutT> t(nRows, nCols, nSlices);
		t.RandomGaussian(seed);
		return t;
	}

	template<TensorExpression TenT>
	auto ZerosLike(const TenT& ten) noexcept
	{
		using T = std::remove_cvref_t<TenT>;
		return Tensor<typename T::ScalarType, T::ProviderValue, T::Layout, T::StaticRows, T::StaticCols, T::StaticSlices>(ten.Rows(), ten.Cols(), ten.Slices(),
																														 typename T::ScalarType(0));
	}

	template<TensorExpression TenT>
	auto OnesLike(const TenT& ten) noexcept
	{
		using T = std::remove_cvref_t<TenT>;
		return Tensor<typename T::ScalarType, T::ProviderValue, T::Layout, T::StaticRows, T::StaticCols, T::StaticSlices>(ten.Rows(), ten.Cols(), ten.Slices(),
																														 typename T::ScalarType(1));
	}

	template<MatrixExpression MatT, TensorExpression TenT>
	Tensor<typename std::remove_cvref_t<MatT>::ScalarType, std::remove_cvref_t<TenT>::ProviderValue, TensorLayout::RowColSlice>
		BatchedMultiply(const MatT& lhs, const TenT& rhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation,
						const typename std::remove_cvref_t<MatT>::ScalarType alpha, const typename std::remove_cvref_t<MatT>::ScalarType beta) noexcept
	{
		using M = std::remove_cvref_t<MatT>;
		using T = std::remove_cvref_t<TenT>;
		using ScalarT = typename M::ScalarType;
		const std::size_t outRows = lhsOperation == MatrixOperation::None ? lhs.Rows() : lhs.Cols();
		const std::size_t outCols = rhsOperation == MatrixOperation::None ? rhs.Cols() : rhs.Rows();
		Tensor<ScalarT, T::ProviderValue, TensorLayout::RowColSlice> out(outRows, outCols, rhs.Slices(), ScalarT(0));
		for (std::size_t k = 0; k < out.Slices(); ++k)
		{
			auto outSlice = out.Slice(k);
			lhs.Multiply(outSlice, rhs.Slice(k), lhsOperation, rhsOperation, alpha, beta);
		}
		return out;
	}

	template<MatrixExpression MatAT, MatrixExpression MatBT>
	Tensor<typename std::remove_cvref_t<MatAT>::ScalarType, std::remove_cvref_t<MatAT>::ProviderValue, TensorLayout::RowColSlice>
		BatchedKroneckerProduct(const MatAT& lhs, const MatBT& rhs, const typename std::remove_cvref_t<MatAT>::ScalarType alpha) noexcept
	{
		using MA = std::remove_cvref_t<MatAT>;
		using ScalarT = typename MA::ScalarType;
		Tensor<ScalarT, MA::ProviderValue, TensorLayout::RowColSlice> out(lhs.Rows(), rhs.Rows(), lhs.Cols(), ScalarT(0));
		Tensor<ScalarT, MA::ProviderValue, TensorLayout::RowColSlice>::BatchedKroneckerProduct(out, lhs, rhs, alpha);
		return out;
	}
}	 // namespace la
