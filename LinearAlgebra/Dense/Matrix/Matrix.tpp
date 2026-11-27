
#pragma once

#include "Dense/Padding.h"

#include <algorithm>
#include <cassert>
#include <utility>

namespace la
{
	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	void DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::AllocatePadded(const std::size_t nRows, const std::size_t nCols, const std::size_t paddedRows,
																									   const std::size_t paddedCols) noexcept
	{
		static_assert(OnHost<ProviderT>() || LayoutT == MatrixLayout::ColumnMajor, "Device/CUDA DenseMatrix only supports MatrixLayout::ColumnMajor (cuBLAS/cuSOLVER requirement)");
		assert(paddedRows >= nRows && paddedCols >= nCols);
		_nRows.Set(nRows);
		_nCols.Set(nCols);
		_paddedRows.Set(paddedRows);
		_paddedCols.Set(paddedCols);

		const std::size_t totalPaddedElems = paddedRows * paddedCols;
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

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	void DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::Deallocate() noexcept
	{
		if constexpr (!UseStaticStorage)
			_storage.Deallocate();
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix() noexcept
	{
		static_assert(OnHost<ProviderT>() || LayoutT == MatrixLayout::ColumnMajor, "Device/CUDA DenseMatrix only supports MatrixLayout::ColumnMajor (cuBLAS/cuSOLVER requirement)");
		if constexpr (RowsT != Dynamic && ColsT != Dynamic)
			AllocatePadded(RowsT, ColsT, DefaultStaticPaddedRows(), DefaultStaticPaddedCols());
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const std::size_t nRows) noexcept : DenseMatrix(nRows, nRows)
	{
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const std::size_t nRows, const std::size_t nCols) noexcept
	{
		if constexpr (RowsT != Dynamic)
			assert(nRows == RowsT);
		if constexpr (ColsT != Dynamic)
			assert(nCols == ColsT);
		const std::size_t padRows = (PaddedRowsT != Dynamic) ? PaddedRowsT : (nRows == 0 ? std::size_t { 0 } : Padded<LayoutT == MatrixLayout::ColumnMajor, T, ProviderT>(nRows));
		const std::size_t padCols = (PaddedColsT != Dynamic) ? PaddedColsT : (nCols == 0 ? std::size_t { 0 } : Padded<LayoutT == MatrixLayout::RowMajor, T, ProviderT>(nCols));
		AllocatePadded(nRows, nCols, padRows, padCols);
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const std::size_t nRows, const std::size_t nCols, const T value) noexcept
		: DenseMatrix(nRows, nCols)
	{
		this->Fill(value);
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const MatrixPaddedShape paddedShape) noexcept
		requires (RowsT != Dynamic && ColsT != Dynamic)
	{
		if constexpr (PaddedRowsT != Dynamic)
			assert(paddedShape.rows == PaddedRowsT);
		if constexpr (PaddedColsT != Dynamic)
			assert(paddedShape.cols == PaddedColsT);
		assert(paddedShape.rows >= RowsT && paddedShape.cols >= ColsT);
		AllocatePadded(RowsT, ColsT, paddedShape.rows, paddedShape.cols);
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const std::size_t nRows, const std::size_t nCols, const MatrixPaddedShape paddedShape) noexcept
	{
		if constexpr (RowsT != Dynamic)
			assert(nRows == RowsT);
		if constexpr (ColsT != Dynamic)
			assert(nCols == ColsT);
		if constexpr (PaddedRowsT != Dynamic)
			assert(paddedShape.rows == PaddedRowsT);
		if constexpr (PaddedColsT != Dynamic)
			assert(paddedShape.cols == PaddedColsT);
		assert(paddedShape.rows >= nRows && paddedShape.cols >= nCols);
		AllocatePadded(nRows, nCols, paddedShape.rows, paddedShape.cols);
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const std::size_t nRows, const std::size_t nCols, const T value,
																							   const MatrixPaddedShape paddedShape) noexcept
		: DenseMatrix(nRows, nCols, paddedShape)
	{
		this->Fill(value);
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const DenseMatrix& rhs) noexcept
	{
		AllocatePadded(rhs.Rows(), rhs.Cols(), rhs.PaddedRows(), rhs.PaddedCols());
		this->CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(DenseMatrix&& rhs) noexcept
		: _nRows(rhs._nRows), _nCols(rhs._nCols), _paddedRows(rhs._paddedRows), _paddedCols(rhs._paddedCols), _storage(rhs._storage)
	{
		if constexpr (!UseStaticStorage)
			rhs._storage.ptr = nullptr;
		if constexpr (RowsT == Dynamic)
			rhs._nRows.Set(0);
		if constexpr (ColsT == Dynamic)
			rhs._nCols.Set(0);
		if constexpr (PaddedRowsT == Dynamic)
			rhs._paddedRows.Set(0);
		if constexpr (PaddedColsT == Dynamic)
			rhs._paddedCols.Set(0);
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	template<MatrixExpression OtherMatT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const OtherMatT& rhs) noexcept
	{
		using OtherType = std::remove_cvref_t<OtherMatT>;
		static_assert(OtherType::ProviderValue == ProviderT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, T>);
		static_assert(detail::AreStaticExtentsCompatible(RowsT, OtherType::StaticRows));
		static_assert(detail::AreStaticExtentsCompatible(ColsT, OtherType::StaticCols));
		const std::size_t padRows = (PaddedRowsT != Dynamic) ? PaddedRowsT : (rhs.Rows() == 0 ? std::size_t { 0 } : Padded<LayoutT == MatrixLayout::ColumnMajor, T, ProviderT>(rhs.Rows()));
		const std::size_t padCols = (PaddedColsT != Dynamic) ? PaddedColsT : (rhs.Cols() == 0 ? std::size_t { 0 } : Padded<LayoutT == MatrixLayout::RowMajor, T, ProviderT>(rhs.Cols()));
		AllocatePadded(rhs.Rows(), rhs.Cols(), padRows, padCols);
		this->CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	template<MatrixExpression OtherMatT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const OtherMatT& rhs, const std::size_t colStart, const std::size_t colEnd) noexcept
		: DenseMatrix(rhs.SubMatrix(0, rhs.Rows(), colStart, colEnd - colStart))
	{
		assert(colStart <= colEnd && colEnd <= rhs.Cols());
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const std::vector<T>& rhs, const std::size_t nRows, const std::size_t nCols) noexcept
		: DenseMatrix(nRows, nCols)
	{
		this->CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	template<VectorExpression VecT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const VecT& rhs) noexcept : DenseMatrix(rhs.Size(), 1)
	{
		this->Column(0).CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	template<VectorExpression VecT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::DenseMatrix(const VecT& rhs, const std::size_t startOffset, const std::size_t nRows,
																							   const std::size_t nCols) noexcept
		: DenseMatrix(nRows, nCols)
	{
		assert(startOffset + nRows * nCols <= rhs.Size());
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 0; j < nCols; ++j)
				this->Column(j).CopyFrom(rhs.SubVector(startOffset + j * nRows, nRows));
		}
		else
		{
			for (std::size_t i = 0; i < nRows; ++i)
				this->Row(i).CopyFrom(rhs.SubVector(startOffset + i * nCols, nCols));
		}
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>&
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::operator=(const DenseMatrix& rhs) noexcept
	{
		if (this == &rhs)
			return *this;
		if (this->Rows() != rhs.Rows() || this->Cols() != rhs.Cols())
		{
			if constexpr (RowsT == Dynamic && ColsT == Dynamic)
			{
				Deallocate();
				const std::size_t padRows = (PaddedRowsT != Dynamic) ? PaddedRowsT : rhs.Rows();
				const std::size_t padCols = (PaddedColsT != Dynamic) ? PaddedColsT : rhs.Cols();
				AllocatePadded(rhs.Rows(), rhs.Cols(), padRows, padCols);
			}
			else
				assert(false && "Cannot resize static DenseMatrix");
		}
		this->CopyFrom(rhs);
		return *this;
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>&
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::operator=(DenseMatrix&& rhs) noexcept
	{
		if (this == &rhs)
			return *this;

		Deallocate();
		_nRows = rhs._nRows;
		_nCols = rhs._nCols;
		_paddedRows = rhs._paddedRows;
		_paddedCols = rhs._paddedCols;
		_storage = rhs._storage;
		if constexpr (!UseStaticStorage)
			rhs._storage.ptr = nullptr;
		if constexpr (RowsT == Dynamic)
			rhs._nRows.Set(0);
		if constexpr (ColsT == Dynamic)
			rhs._nCols.Set(0);
		if constexpr (PaddedRowsT == Dynamic)
			rhs._paddedRows.Set(0);
		if constexpr (PaddedColsT == Dynamic)
			rhs._paddedCols.Set(0);
		return *this;
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	template<MatrixExpression OtherMatT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>&
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::operator=(const OtherMatT& rhs) noexcept
	{
		if (this->Rows() != rhs.Rows() || this->Cols() != rhs.Cols())
		{
			if constexpr (RowsT == Dynamic && ColsT == Dynamic)
			{
				Deallocate();
				const std::size_t padRows = (PaddedRowsT != Dynamic) ? PaddedRowsT : rhs.Rows();
				const std::size_t padCols = (PaddedColsT != Dynamic) ? PaddedColsT : rhs.Cols();
				AllocatePadded(rhs.Rows(), rhs.Cols(), padRows, padCols);
			}
			else
				assert(false && "Cannot resize static DenseMatrix");
		}
		this->CopyFrom(rhs);
		return *this;
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>::~DenseMatrix() noexcept
	{
		Deallocate();
	}

	template<typename DerivedT, typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	std::ostream& operator<<(std::ostream& os, const MatrixBase<DerivedT, T, ProviderT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>& mat) noexcept
	{
		const auto v = mat.Get();
		for (std::size_t i = 0; i < mat.Rows(); ++i)
		{
			for (std::size_t j = 0; j < mat.Cols(); ++j)
			{
				if constexpr (LayoutT == MatrixLayout::ColumnMajor)
					os << v[i + j * mat.Rows()] << ",";
				else
					os << v[i * mat.Cols() + j] << ",";
			}
			os << "\n";
		}
		return os;
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT>
	constexpr DenseMatrix<T, ProviderT, LayoutT> LinSpace(const T x0, const T x1, const std::size_t nRows, const std::size_t nCols) noexcept
	{
		DenseMatrix<T, ProviderT, LayoutT> m(nRows, nCols);
		m.LinSpace(x0, x1);
		return m;
	}

	template<typename T, Provider ProviderT, std::size_t RowsT, std::size_t ColsT, MatrixLayout LayoutT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
		requires (RowsT != Dynamic && ColsT != Dynamic)
	constexpr DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT> LinSpace(const T x0, const T x1) noexcept
	{
		DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT> m;
		m.LinSpace(x0, x1);
		return m;
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT>
	constexpr DenseMatrix<T, ProviderT, LayoutT> Eye(const std::size_t nRows) noexcept
	{
		DenseMatrix<T, ProviderT, LayoutT> m(nRows, nRows);
		m.MakeIdentity();
		return m;
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT>
	DenseMatrix<T, ProviderT, LayoutT> RandomUniform(const std::size_t nRows, const std::size_t nCols, const unsigned seed) noexcept
	{
		DenseMatrix<T, ProviderT, LayoutT> m(nRows, nCols);
		m.RandomUniform(seed);
		return m;
	}

	template<typename T, Provider ProviderT, MatrixLayout LayoutT>
	DenseMatrix<T, ProviderT, LayoutT> RandomGaussian(const std::size_t nRows, const std::size_t nCols, const unsigned seed) noexcept
	{
		DenseMatrix<T, ProviderT, LayoutT> m(nRows, nCols);
		m.RandomGaussian(seed);
		return m;
	}

	template<MatrixExpression Mat1T, MatrixExpression Mat2T>
	void RandomShuffleColumnsPair(Mat1T& m1, Mat2T& m2, const unsigned seed) noexcept
	{
		m1.RandomShuffleColumnsPair(m2, seed);
	}

	template<typename T, Provider ProviderT>
	void RandomShuffleColumnsPair(Matrix<T, ProviderT>& m1, Matrix<T, ProviderT>& m2, const unsigned seed) noexcept
	{
		m1.RandomShuffleColumnsPair(m2, seed);
	}

	template<VectorExpression Vec1T, VectorExpression Vec2T>
	auto KroneckerProduct(const Vec1T& lhs, const Vec2T& rhs, const typename std::remove_cvref_t<Vec1T>::ScalarType alpha) noexcept
	{
		using V1 = std::remove_cvref_t<Vec1T>;
		using V2 = std::remove_cvref_t<Vec2T>;
		using ScalarT = typename V1::ScalarType;
		DenseMatrix<ScalarT, V1::ProviderValue, MatrixLayout::ColumnMajor, V1::StaticSize, V2::StaticSize> out(lhs.Size(), rhs.Size(), ScalarT(0));
		DenseMatrix<ScalarT, V1::ProviderValue, MatrixLayout::ColumnMajor, V1::StaticSize, V2::StaticSize>::KroneckerProduct(out, lhs, rhs, alpha);
		return out;
	}

	template<typename T, Provider ProviderT>
	DenseMatrix<T, ProviderT, MatrixLayout::ColumnMajor> KroneckerProduct(const VectorView<const T, ProviderT>& lhs, const VectorView<const T, ProviderT>& rhs, const T alpha) noexcept
	{
		DenseMatrix<T, ProviderT, MatrixLayout::ColumnMajor> out(lhs.Size(), rhs.Size(), T(0));
		DenseMatrix<T, ProviderT, MatrixLayout::ColumnMajor>::KroneckerProduct(out, lhs, rhs, alpha);
		return out;
	}

	template<MatrixExpression MatT>
	auto Transpose(const MatT& mat) noexcept
	{
		using M = std::remove_cvref_t<MatT>;
		return DenseMatrix<typename M::ScalarType, M::ProviderValue, M::Layout, M::StaticCols, M::StaticRows>(mat.TransposeView());
	}

	template<MatrixExpression OutMatT, MatrixExpression InMatT>
	void Transpose(OutMatT& out, const InMatT& in) noexcept
		requires std::remove_cvref_t<OutMatT>::IsMutable
	{
		out.CopyFrom(in.TransposeView());
	}

	template<MatrixExpression MatT>
	auto ZerosLike(const MatT& mat) noexcept
	{
		using M = std::remove_cvref_t<MatT>;
		return DenseMatrix<typename M::ScalarType, M::ProviderValue, M::Layout, M::StaticRows, M::StaticCols>(mat.Rows(), mat.Cols(), typename M::ScalarType(0));
	}

	template<MatrixExpression MatT>
	auto OnesLike(const MatT& mat) noexcept
	{
		using M = std::remove_cvref_t<MatT>;
		return DenseMatrix<typename M::ScalarType, M::ProviderValue, M::Layout, M::StaticRows, M::StaticCols>(mat.Rows(), mat.Cols(), typename M::ScalarType(1));
	}
}	 // namespace la
