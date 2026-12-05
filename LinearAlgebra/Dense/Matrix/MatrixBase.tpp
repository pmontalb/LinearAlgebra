
#pragma once

#include "Routines/Host/Backend/Dense/Blas/Level2.h"
#include "Routines/Host/Backend/Dense/Blas/Level3.h"

#include "Utilities/Compare.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace la
{
	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DenseMatrixView<T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::View() noexcept
		requires IsMutable
	{
		return DenseMatrixView<ValueType, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>(Data(), Rows(), Cols(), RowStride(), ColStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DenseMatrixView<const std::remove_const_t<T>, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::View() const noexcept
	{
		return DenseMatrixView<const ScalarType, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>(Data(), Rows(), Cols(), RowStride(), ColStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DenseMatrixView<const std::remove_const_t<T>, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ConstView() const noexcept
	{
		return View();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DenseMatrixView<T, DomainT, LayoutT, Dynamic, Dynamic, RowStrideT, ColStrideT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::SubMatrix(const std::size_t rowStart, const std::size_t nRows, const std::size_t colStart,
																								   const std::size_t nCols) noexcept
		requires IsMutable
	{
		LA_ASSUME(rowStart + nRows <= Rows());
		LA_ASSUME(colStart + nCols <= Cols());
		return DenseMatrixView<ValueType, DomainT, LayoutT, Dynamic, Dynamic, RowStrideT, ColStrideT>(Data() + rowStart * RowStride() + colStart * ColStride(), nRows, nCols,
																										RowStride(), ColStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DenseMatrixView<const std::remove_const_t<T>, DomainT, LayoutT, Dynamic, Dynamic, RowStrideT, ColStrideT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::SubMatrix(const std::size_t rowStart, const std::size_t nRows, const std::size_t colStart,
																								   const std::size_t nCols) const noexcept
	{
		LA_ASSUME(rowStart + nRows <= Rows());
		LA_ASSUME(colStart + nCols <= Cols());
		return DenseMatrixView<const ScalarType, DomainT, LayoutT, Dynamic, Dynamic, RowStrideT, ColStrideT>(Data() + rowStart * RowStride() + colStart * ColStride(), nRows, nCols,
																											   RowStride(), ColStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<std::size_t SubRowsT, std::size_t SubColsT>
	constexpr DenseMatrixView<T, DomainT, LayoutT, SubRowsT, SubColsT, RowStrideT, ColStrideT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::SubMatrix(const std::size_t rowStart, const std::size_t colStart) noexcept
		requires IsMutable
	{
		static_assert(SubRowsT != Dynamic && SubColsT != Dynamic);
		LA_ASSUME(rowStart + SubRowsT <= Rows());
		LA_ASSUME(colStart + SubColsT <= Cols());
		return DenseMatrixView<ValueType, DomainT, LayoutT, SubRowsT, SubColsT, RowStrideT, ColStrideT>(Data() + rowStart * RowStride() + colStart * ColStride(), SubRowsT, SubColsT,
																										  RowStride(), ColStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<std::size_t SubRowsT, std::size_t SubColsT>
	constexpr DenseMatrixView<const std::remove_const_t<T>, DomainT, LayoutT, SubRowsT, SubColsT, RowStrideT, ColStrideT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::SubMatrix(const std::size_t rowStart, const std::size_t colStart) const noexcept
	{
		static_assert(SubRowsT != Dynamic && SubColsT != Dynamic);
		LA_ASSUME(rowStart + SubRowsT <= Rows());
		LA_ASSUME(colStart + SubColsT <= Cols());
		return DenseMatrixView<const ScalarType, DomainT, LayoutT, SubRowsT, SubColsT, RowStrideT, ColStrideT>(Data() + rowStart * RowStride() + colStart * ColStride(), SubRowsT,
																												 SubColsT, RowStride(), ColStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DenseMatrixView<T, DomainT, MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::OppositeLayout, ColsT, RowsT, ColStrideT, RowStrideT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::TransposeView() noexcept
		requires IsMutable
	{
		return DenseMatrixView<ValueType, DomainT, OppositeLayout, ColsT, RowsT, ColStrideT, RowStrideT>(Data(), Cols(), Rows(), ColStride(), RowStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DenseMatrixView<const std::remove_const_t<T>, DomainT, MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::OppositeLayout, ColsT, RowsT,
							  ColStrideT, RowStrideT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::TransposeView() const noexcept
	{
		return DenseMatrixView<const ScalarType, DomainT, OppositeLayout, ColsT, RowsT, ColStrideT, RowStrideT>(Data(), Cols(), Rows(), ColStride(), RowStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr VectorView<T, DomainT, RowsT, RowStrideT> MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Column(const std::size_t column) noexcept
		requires IsMutable
	{
		LA_ASSUME(column < Cols());
		return VectorView<ValueType, DomainT, RowsT, RowStrideT>(Data() + column * ColStride(), Rows(), RowStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr VectorView<const std::remove_const_t<T>, DomainT, RowsT, RowStrideT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Column(const std::size_t column) const noexcept
	{
		LA_ASSUME(column < Cols());
		return VectorView<const ScalarType, DomainT, RowsT, RowStrideT>(Data() + column * ColStride(), Rows(), RowStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr VectorView<T, DomainT, ColsT, ColStrideT> MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Row(const std::size_t row) noexcept
		requires IsMutable
	{
		LA_ASSUME(row < Rows());
		return VectorView<ValueType, DomainT, ColsT, ColStrideT>(Data() + row * RowStride(), Cols(), ColStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr VectorView<const std::remove_const_t<T>, DomainT, ColsT, ColStrideT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Row(const std::size_t row) const noexcept
	{
		LA_ASSUME(row < Rows());
		return VectorView<const ScalarType, DomainT, ColsT, ColStrideT>(Data() + row * RowStride(), Cols(), ColStride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr VectorView<T, DomainT, Dynamic, 1> MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::AsVector() noexcept
		requires IsMutable
	{
		LA_ASSUME(IsContiguous());
		return VectorView<ValueType, DomainT, Dynamic, 1>(Data(), Size(), 1);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr VectorView<const std::remove_const_t<T>, DomainT, Dynamic, 1> MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::AsVector() const noexcept
	{
		LA_ASSUME(IsContiguous());
		return VectorView<const ScalarType, DomainT, Dynamic, 1>(Data(), Size(), 1);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixLayout TargetLayoutT>
	auto MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ToLayout() const noexcept
	{
		return DenseMatrix<ScalarType, DomainT, TargetLayoutT, RowsT, ColsT>(*this);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	std::vector<typename MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ScalarType>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Get() const noexcept
	{
		std::vector<ScalarType> ret;
		if (Empty())
			return ret;

		if (IsContiguous())
		{
			ret.resize(Size());
			if constexpr (OnHost<DomainT>())
				host::kernel::Copy(ret.data(), Data(), Size());
			else
			{
				if constexpr (OnHost<DomainT>())
					la::host::kernel::Copy(ret.data(), Data(), Size());
				else
					LA_CUDA_CHECK(la::routines::cuda::Copy(ret.data(), Data(), Size()));
			}
			return ret;
		}

		ret.resize(Size());
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 0; j < Cols(); ++j)
			{
				const auto colHost = Column(j).Get();
				host::kernel::Copy(ret.data() + j * Rows(), colHost.data(), Rows());
			}
		}
		else
		{
			for (std::size_t i = 0; i < Rows(); ++i)
			{
				const auto rowHost = Row(i).Get();
				host::kernel::Copy(ret.data() + i * Cols(), rowHost.data(), Cols());
			}
		}
		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OtherMatT>
	constexpr DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::CopyFrom(const OtherMatT& rhs) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherMatT>;
		static_assert(OtherType::DomainValue == DomainT, "Cannot CopyFrom across different memory domains");
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		static_assert(detail::AreStaticExtentsCompatible(RowsT, OtherType::StaticRows));
		static_assert(detail::AreStaticExtentsCompatible(ColsT, OtherType::StaticCols));
		LA_ASSUME(Rows() == rhs.Rows());
		LA_ASSUME(Cols() == rhs.Cols());

		if (Empty())
			return Self();

		if constexpr (OtherType::Layout == LayoutT)
		{
			if constexpr (!DerivedT::IsView && !OtherType::Derived::IsView)
			{
				if (PaddedRows() == rhs.PaddedRows() && PaddedCols() == rhs.PaddedCols())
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

		if constexpr (OnHost<DomainT>())
		{
			for (std::size_t j = 0; j < Cols(); ++j)
			{
				for (std::size_t i = 0; i < Rows(); ++i)
					(*this)(i, j) = rhs(i, j);
			}
		}
		else if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 0; j < Cols(); ++j)
				Column(j).CopyFrom(rhs.Column(j));
		}
		else
		{
			for (std::size_t i = 0; i < Rows(); ++i)
				Row(i).CopyFrom(rhs.Row(i));
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::CopyFrom(const std::vector<ScalarType>& rhs) noexcept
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

		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			LA_ASSUME(IsInnerContiguous());
			for (std::size_t j = 0; j < Cols(); ++j)
			{
				if constexpr (OnHost<DomainT>())
					la::host::kernel::Copy(Column(j).Data(), rhs.data() + j * Rows(), Rows());
				else
					LA_CUDA_CHECK(la::routines::cuda::Copy(Column(j).Data(), rhs.data() + j * Rows(), Rows()));
			}
			return Self();
		}
		else
		{
			LA_ASSUME(IsInnerContiguous());
			for (std::size_t i = 0; i < Rows(); ++i)
			{
				if constexpr (OnHost<DomainT>())
					la::host::kernel::Copy(Row(i).Data(), rhs.data() + i * Cols(), Cols());
				else
					LA_CUDA_CHECK(la::routines::cuda::Copy(Row(i).Data(), rhs.data() + i * Cols(), Cols()));
			}
			return Self();
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Fill(const ScalarType value) noexcept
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

		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 0; j < Cols(); ++j)
				Column(j).Fill(value);
		}
		else
		{
			for (std::size_t i = 0; i < Rows(); ++i)
				Row(i).Fill(value);
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ZeroPadding() noexcept
		requires IsMutable
	{
		if (!IsPadded() || Data() == nullptr)
			return Self();

		const std::size_t innerDim = (LayoutT == MatrixLayout::ColumnMajor) ? Rows() : Cols();
		const std::size_t outerDim = (LayoutT == MatrixLayout::ColumnMajor) ? Cols() : Rows();
		const std::size_t paddedInner = (LayoutT == MatrixLayout::ColumnMajor) ? PaddedRows() : PaddedCols();
		const std::size_t paddedOuter = (LayoutT == MatrixLayout::ColumnMajor) ? PaddedCols() : PaddedRows();
		const std::size_t outerStride = LeadingDimension();

		if (paddedInner > innerDim)
		{
			const std::size_t innerPad = paddedInner - innerDim;
			for (std::size_t o = 0; o < outerDim; ++o)
			{
				if constexpr (OnHost<DomainT>())
					host::kernel::Zero(Data() + o * outerStride + innerDim, innerPad);
				else
				{
					if constexpr (OnHost<DomainT>())
						la::host::kernel::Fill(Data() + o * outerStride + innerDim, ScalarType(0), innerPad);
					else
						LA_CUDA_CHECK(la::routines::cuda::Fill(Data() + o * outerStride + innerDim, ScalarType(0), innerPad));
				}
			}
		}

		if (paddedOuter > outerDim)
		{
			const std::size_t tailElems = (paddedOuter - outerDim) * outerStride;
			if constexpr (OnHost<DomainT>())
				host::kernel::Zero(Data() + outerDim * outerStride, tailElems);
			else
			{
				if constexpr (OnHost<DomainT>())
					la::host::kernel::Fill(Data() + outerDim * outerStride, ScalarType(0), tailElems);
				else
					LA_CUDA_CHECK(la::routines::cuda::Fill(Data() + outerDim * outerStride, ScalarType(0), tailElems));
			}
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Reciprocal() noexcept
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

		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 0; j < Cols(); ++j)
				Column(j).Reciprocal();
		}
		else
		{
			for (std::size_t i = 0; i < Rows(); ++i)
				Row(i).Reciprocal();
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::LinSpace(const ScalarType x0, const ScalarType x1) noexcept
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

		Vector<ScalarType, DomainT> tmpVec(Size());
		tmpVec.LinSpace(x0, x1);
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 0; j < Cols(); ++j)
				Column(j).CopyFrom(tmpVec.SubVector(j * Rows(), Rows()));
		}
		else
		{
			for (std::size_t i = 0; i < Rows(); ++i)
				Row(i).CopyFrom(tmpVec.SubVector(i * Cols(), Cols()));
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::MakeIdentity() noexcept
		requires IsMutable
	{
		LA_ASSUME(Rows() == Cols());
		if (Empty())
			return Self();

		Fill(ScalarType(0));
		VectorView<ScalarType, DomainT, Dynamic, Dynamic> diag(Data(), Rows(), RowStride() + ColStride());
		diag.Fill(ScalarType(1));
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	constexpr DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Transpose() noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if constexpr (!DerivedT::IsView && RowsT == Dynamic && ColsT == Dynamic)
		{
			Self() = DerivedT(TransposeView());
			return Self();
		}
		else
		{
			LA_ASSUME(Rows() == Cols());
			const DenseMatrix<ScalarType, DomainT, LayoutT, RowsT, ColsT> transposed(TransposeView());
			return CopyFrom(transposed);
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression VecT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::SetColumn(const VecT& columnVector, const std::size_t column) noexcept
		requires IsMutable
	{
		Column(column).CopyFrom(columnVector);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression VecT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::SetRow(const VecT& rowVector, const std::size_t row) noexcept
		requires IsMutable
	{
		Row(row).CopyFrom(rowVector);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OtherMatT>
	DenseMatrix<std::remove_const_t<T>, DomainT, LayoutT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Add(const OtherMatT& rhs, const MatrixOperation lhsOperation,
																						   const MatrixOperation rhsOperation, const ScalarType alpha,
																						   const ScalarType beta) const noexcept
	{
		using OtherType = std::remove_cvref_t<OtherMatT>;
		static_assert(OtherType::DomainValue == DomainT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);

		const auto nRows = lhsOperation == MatrixOperation::None ? Rows() : Cols();
		const std::size_t nCols = lhsOperation == MatrixOperation::None ? Cols() : Rows();
		LA_ASSUME(nRows == (rhsOperation == MatrixOperation::None ? rhs.Rows() : rhs.Cols()));
		LA_ASSUME(nCols == (rhsOperation == MatrixOperation::None ? rhs.Cols() : rhs.Rows()));

		DenseMatrix<ScalarType, DomainT, LayoutT> out(nRows, nCols, ScalarType(0));
		if (!out.Empty())
		{
			if (lhsOperation == MatrixOperation::None)
				out.CopyFrom(*this);
			else
				out.CopyFrom(TransposeView());

			out.AddEqual(rhs, MatrixOperation::None, rhsOperation, alpha, beta);
		}

		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OtherMatT>
	DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::AddEqual(const OtherMatT& rhs, const MatrixOperation lhsOperation,
																										 const MatrixOperation rhsOperation, const ScalarType alpha,
																										 const ScalarType beta) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherMatT>;
		static_assert(OtherType::DomainValue == DomainT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		assert((lhsOperation == MatrixOperation::None ? Rows() : Cols()) == (rhsOperation == MatrixOperation::None ? rhs.Rows() : rhs.Cols()));
		assert((lhsOperation == MatrixOperation::None ? Cols() : Rows()) == (rhsOperation == MatrixOperation::None ? rhs.Cols() : rhs.Rows()));

		if (Empty())
			return Self();

		if (lhsOperation == MatrixOperation::None && rhsOperation == MatrixOperation::None && OtherType::Layout == LayoutT && IsInnerContiguous() && rhs.IsInnerContiguous())
		{
			if constexpr (!DerivedT::IsView && !OtherType::Derived::IsView)
			{
				if (PaddedRows() == rhs.PaddedRows() && PaddedCols() == rhs.PaddedCols())
				{
					VectorView<ValueType, DomainT, Dynamic, 1> dstView(Data(), PaddedSize(), 1);
					const VectorView<const ScalarType, DomainT, Dynamic, 1> srcView(rhs.Data(), rhs.PaddedSize(), 1);
					if (la::IsNotEqual(alpha, ScalarType(1)))
						la::Scale(dstView, alpha);
					la::ScaledMultiplyAddEqual(dstView, srcView, beta);
					return Self();
				}
			}
			if (IsContiguous() && rhs.IsContiguous())
			{
				const std::size_t colRows = (LayoutT == MatrixLayout::ColumnMajor) ? Rows() : Cols();
				const std::size_t colCols = (LayoutT == MatrixLayout::ColumnMajor) ? Cols() : Rows();
				if constexpr (OnHost<DomainT>())
					la::host::kernel::AddEqualMatrix(Data(), rhs.Data(), colRows, colCols, LeadingDimension(), rhs.LeadingDimension(), MatrixOperation::None,
																MatrixOperation::None, alpha, beta);
				else
					LA_CUDA_CHECK(la::routines::cuda::AddEqualMatrix(Data(), rhs.Data(), colRows, colCols, LeadingDimension(), rhs.LeadingDimension(), MatrixOperation::None,
																  MatrixOperation::None, alpha, beta));
				return Self();
			}
		}

		const auto doAdd = [&](const auto& rhsOriented) noexcept
		{
			if constexpr (LayoutT == MatrixLayout::ColumnMajor)
			{
				for (std::size_t j = 0; j < Cols(); ++j)
				{
					auto col = Column(j);
					if (la::IsNotEqual(alpha, ScalarType(1)))
						col.Scale(alpha);
					col.AddEqual(rhsOriented.Column(j), beta);
				}
			}
			else
			{
				for (std::size_t i = 0; i < Rows(); ++i)
				{
					auto row = Row(i);
					if (la::IsNotEqual(alpha, ScalarType(1)))
						row.Scale(alpha);
					row.AddEqual(rhsOriented.Row(i), beta);
				}
			}
		};

		if (lhsOperation == MatrixOperation::None)
		{
			if (rhsOperation == MatrixOperation::None)
				doAdd(rhs);
			else
				doAdd(rhs.TransposeView());
		}
		else
		{
			DenseMatrix<ScalarType, DomainT, LayoutT> tmp(TransposeView());
			if (rhsOperation == MatrixOperation::None)
				tmp.AddEqual(rhs, MatrixOperation::None, MatrixOperation::None, alpha, beta);
			else
				tmp.AddEqual(rhs.TransposeView(), MatrixOperation::None, MatrixOperation::None, alpha, beta);
			CopyFrom(tmp);
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Scale(const ScalarType alpha) noexcept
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

		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 0; j < Cols(); ++j)
				Column(j).Scale(alpha);
		}
		else
		{
			for (std::size_t i = 0; i < Rows(); ++i)
				Row(i).Scale(alpha);
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OtherMatT>
	DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ElementWiseProduct(const OtherMatT& rhs, const ScalarType alpha) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherMatT>;
		static_assert(OtherType::DomainValue == DomainT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		LA_ASSUME(Rows() == rhs.Rows());
		LA_ASSUME(Cols() == rhs.Cols());

		if (Empty())
			return Self();

		if constexpr (OtherType::Layout == LayoutT)
		{
			if constexpr (!DerivedT::IsView && !OtherType::Derived::IsView)
			{
				if (PaddedRows() == rhs.PaddedRows() && PaddedCols() == rhs.PaddedCols())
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

		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 0; j < Cols(); ++j)
				Column(j).ElementWiseProduct(rhs.Column(j), alpha);
		}
		else
		{
			for (std::size_t i = 0; i < Rows(); ++i)
				Row(i).ElementWiseProduct(rhs.Row(i), alpha);
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	typename MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ScalarType
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::EuclideanNorm() const noexcept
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
		const DenseMatrix<ScalarType, DomainT, LayoutT> tmp(*this);
		return tmp.EuclideanNorm();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression VecT>
	Vector<std::remove_const_t<T>, DomainT, (RowsT == ColsT ? RowsT : Dynamic)>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Dot(const VecT& rhs, const MatrixOperation lhsOperation, const ScalarType alpha,
																						   const ScalarType beta) const noexcept
	{
		static constexpr std::size_t OutSizeT = (RowsT == ColsT ? RowsT : Dynamic);
		const std::size_t outSize = lhsOperation == MatrixOperation::None ? Rows() : Cols();
		Vector<ScalarType, DomainT, OutSizeT> out(outSize, ScalarType(0));
		Dot(out, rhs, lhsOperation, alpha, beta);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression OutVecT, VectorExpression InVecT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Dot(OutVecT& out, const InVecT& rhs, const MatrixOperation lhsOperation,
																								const ScalarType alpha, const ScalarType beta) const noexcept
		requires std::remove_cvref_t<OutVecT>::IsMutable
	{
		LA_ASSUME(out.Size() == (lhsOperation == MatrixOperation::None ? Rows() : Cols()));
		LA_ASSUME(rhs.Size() == (lhsOperation == MatrixOperation::None ? Cols() : Rows()));
		if (Empty())
			return;

		if constexpr (OnHost<DomainT>())
		{
			if (lhsOperation == MatrixOperation::None)
				la::Dot<MatrixOperation::NoOp>(out, Self(), rhs, alpha, beta);
			else
				la::Dot<MatrixOperation::Transpose>(out, Self(), rhs, alpha, beta);
		}
		else if (IsInnerContiguous() && out.IsContiguous() && rhs.IsContiguous())
		{
			if (lhsOperation == MatrixOperation::None)
				la::Dot<MatrixOperation::NoOp>(out, Self(), rhs, alpha, beta);
			else
				la::Dot<MatrixOperation::Transpose>(out, Self(), rhs, alpha, beta);
		}
		else
		{
			const DenseMatrix<ScalarType, DomainT, MatrixLayout::ColumnMajor> matContig(*this);
			const Vector<ScalarType, DomainT> rhsContig(rhs);
			Vector<ScalarType, DomainT> outContig(out);
			if (lhsOperation == MatrixOperation::None)
				la::Dot<MatrixOperation::NoOp>(outContig, matContig, rhsContig, alpha, beta);
			else
				la::Dot<MatrixOperation::Transpose>(outContig, matContig, rhsContig, alpha, beta);
			out.CopyFrom(outContig);
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression VecT>
	DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::AddEqualBroadcast(const VecT& rhs, const bool rowWise,
																												   const ScalarType alpha) noexcept
		requires IsMutable
	{
		const std::size_t onesLen = rowWise ? Rows() : Cols();
		const Vector<ScalarType, DomainT> ones(onesLen, ScalarType(1));
		return AddEqualBroadcast(rhs, ones, rowWise, alpha);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression VecT, VectorExpression CacheVecT>
	DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::AddEqualBroadcast(const VecT& rhs, const CacheVecT& cache, const bool rowWise,
																												   const ScalarType alpha) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		LA_ASSUME(rowWise ? (rhs.Size() == Cols() && cache.Size() == Rows()) : (rhs.Size() == Rows() && cache.Size() == Cols()));
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			if (IsInnerContiguous() && rhs.IsContiguous() && cache.IsContiguous())
			{
				const ScalarType* const xPtr = rowWise ? cache.Data() : rhs.Data();
				const ScalarType* const yPtr = rowWise ? rhs.Data() : cache.Data();
				if constexpr (OnHost<DomainT>())
					la::host::kernel::KroneckerProduct(Data(), xPtr, yPtr, alpha, Rows(), Cols(), LeadingDimension());
				else
					LA_CUDA_CHECK(la::routines::cuda::KroneckerProduct(Data(), xPtr, yPtr, Rows(), Cols(), LeadingDimension(), alpha));
				return Self();
			}
		}

		if (rowWise)
		{
			for (std::size_t i = 0; i < Rows(); ++i)
				Row(i).AddEqual(rhs, alpha);
		}
		else
		{
			for (std::size_t j = 0; j < Cols(); ++j)
				Column(j).AddEqual(rhs, alpha);
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OutMatT, VectorExpression LhsVecT, VectorExpression RhsVecT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::KroneckerProduct(OutMatT& out, const LhsVecT& lhs, const RhsVecT& rhs,
																											  const ScalarType alpha) noexcept
		requires std::remove_cvref_t<OutMatT>::IsMutable
	{
		LA_ASSUME(out.Rows() == lhs.Size());
		LA_ASSUME(out.Cols() == rhs.Size());
		if (out.Empty())
			return;

		using OutType = std::remove_cvref_t<OutMatT>;
		if (out.IsInnerContiguous() && lhs.IsContiguous() && rhs.IsContiguous())
		{
			if constexpr (OutType::Layout == MatrixLayout::ColumnMajor)
			{
				if constexpr (OnHost<DomainT>())
					la::host::kernel::KroneckerProduct(out.Data(), lhs.Data(), rhs.Data(), alpha, out.Rows(), out.Cols(), out.LeadingDimension());
				else
					LA_CUDA_CHECK(la::routines::cuda::KroneckerProduct(out.Data(), lhs.Data(), rhs.Data(), out.Rows(), out.Cols(), out.LeadingDimension(), alpha));
			}
			else
			{
				if constexpr (OnHost<DomainT>())
					la::host::kernel::KroneckerProduct(out.Data(), rhs.Data(), lhs.Data(), alpha, out.Cols(), out.Rows(), out.LeadingDimension());
				else
					LA_CUDA_CHECK(la::routines::cuda::KroneckerProduct(out.Data(), rhs.Data(), lhs.Data(), out.Cols(), out.Rows(), out.LeadingDimension(), alpha));
			}
			return;
		}

		ColumnWiseMatrix<ScalarType, DomainT> tmp(out.Rows(), out.Cols(), ScalarType(0));
		const Vector<ScalarType, DomainT> lhsContig(lhs);
		const Vector<ScalarType, DomainT> rhsContig(rhs);
		if constexpr (OnHost<DomainT>())
			la::host::kernel::KroneckerProduct(tmp.Data(), lhsContig.Data(), rhsContig.Data(), alpha, tmp.Rows(), tmp.Cols(), tmp.LeadingDimension());
		else
			LA_CUDA_CHECK(la::routines::cuda::KroneckerProduct(tmp.Data(), lhsContig.Data(), rhsContig.Data(), tmp.Rows(), tmp.Cols(), tmp.LeadingDimension(), alpha));
		out.AddEqual(tmp);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	Vector<std::remove_const_t<T>, DomainT, RowsT> MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::RowWiseSum() const noexcept
	{
		Vector<ScalarType, DomainT, RowsT> out(Rows(), ScalarType(0));
		RowWiseSum(out);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression OutVecT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::RowWiseSum(OutVecT& out) const noexcept
		requires std::remove_cvref_t<OutVecT>::IsMutable
	{
		const Vector<ScalarType, DomainT, ColsT> ones(Cols(), ScalarType(1));
		RowWiseSum(out, ones);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression OutVecT, VectorExpression CacheVecT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::RowWiseSum(OutVecT& out, const CacheVecT& onesCache) const noexcept
		requires std::remove_cvref_t<OutVecT>::IsMutable
	{
		Dot(out, onesCache, MatrixOperation::None, ScalarType(1), ScalarType(0));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	Vector<std::remove_const_t<T>, DomainT, ColsT> MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ColumnWiseSum() const noexcept
	{
		Vector<ScalarType, DomainT, ColsT> out(Cols(), ScalarType(0));
		ColumnWiseSum(out);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression OutVecT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ColumnWiseSum(OutVecT& out) const noexcept
		requires std::remove_cvref_t<OutVecT>::IsMutable
	{
		const Vector<ScalarType, DomainT, RowsT> ones(Rows(), ScalarType(1));
		ColumnWiseSum(out, ones);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression OutVecT, VectorExpression CacheVecT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ColumnWiseSum(OutVecT& out, const CacheVecT& onesCache) const noexcept
		requires std::remove_cvref_t<OutVecT>::IsMutable
	{
		Dot(out, onesCache, MatrixOperation::Transpose, ScalarType(1), ScalarType(0));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression VecT>
	DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ScaleColumns(const VecT& rhs) noexcept
		requires IsMutable
	{
		LA_ASSUME(Cols() == rhs.Size());
		if (Empty())
			return Self();

		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			if (IsInnerContiguous() && rhs.IsContiguous())
			{
				if constexpr (OnHost<DomainT>())
					la::host::kernel::ScaleColumns(Data(), rhs.Data(), Rows(), Cols(), LeadingDimension());
				else
					LA_CUDA_CHECK(la::routines::cuda::ScaleColumns(Data(), rhs.Data(), Rows(), Cols(), LeadingDimension()));
				return Self();
			}
		}

		const auto rhsHost = rhs.Get();
		for (std::size_t j = 0; j < Cols(); ++j)
			Column(j).Scale(rhsHost[j]);
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OtherMatT>
	DenseMatrix<std::remove_const_t<T>, DomainT, LayoutT, (RowsT == ColsT ? RowsT : Dynamic),
				(std::remove_cvref_t<OtherMatT>::StaticRows == std::remove_cvref_t<OtherMatT>::StaticCols ? std::remove_cvref_t<OtherMatT>::StaticCols : Dynamic)>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Multiply(const OtherMatT& rhs, const MatrixOperation lhsOperation,
																								const MatrixOperation rhsOperation, const ScalarType alpha,
																								const ScalarType beta) const noexcept
	{
		using OtherType = std::remove_cvref_t<OtherMatT>;
		static constexpr std::size_t EffLhsRows = (RowsT == ColsT ? RowsT : Dynamic);
		static constexpr std::size_t EffRhsCols = (OtherType::StaticRows == OtherType::StaticCols ? OtherType::StaticCols : Dynamic);
		const std::size_t outRows = lhsOperation == MatrixOperation::None ? Rows() : Cols();
		const std::size_t outCols = rhsOperation == MatrixOperation::None ? rhs.Cols() : rhs.Rows();
		DenseMatrix<ScalarType, DomainT, LayoutT, EffLhsRows, EffRhsCols> out(outRows, outCols, ScalarType(0));
		Multiply(out, rhs, lhsOperation, rhsOperation, alpha, beta);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OutMatT, MatrixExpression OtherMatT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Multiply(OutMatT& out, const OtherMatT& rhs, const MatrixOperation lhsOperation,
																									 const MatrixOperation rhsOperation, const ScalarType alpha,
																									 const ScalarType beta) const noexcept
		requires std::remove_cvref_t<OutMatT>::IsMutable
	{
		assert((lhsOperation == MatrixOperation::None ? Cols() : Rows()) == (rhsOperation == MatrixOperation::None ? rhs.Rows() : rhs.Cols()));
		LA_ASSUME(out.Rows() == (lhsOperation == MatrixOperation::None ? Rows() : Cols()));
		LA_ASSUME(out.Cols() == (rhsOperation == MatrixOperation::None ? rhs.Cols() : rhs.Rows()));
		if (Empty() || rhs.Empty())
			return;

		if (IsInnerContiguous() && rhs.IsInnerContiguous() && out.IsInnerContiguous())
		{
			if (lhsOperation == MatrixOperation::None && rhsOperation == MatrixOperation::None)
				la::Multiply<MatrixOperation::NoOp, MatrixOperation::NoOp>(out, Self(), rhs, alpha, beta);
			else if (lhsOperation == MatrixOperation::Transpose && rhsOperation == MatrixOperation::None)
				la::Multiply<MatrixOperation::Transpose, MatrixOperation::NoOp>(out, Self(), rhs, alpha, beta);
			else if (lhsOperation == MatrixOperation::None && rhsOperation == MatrixOperation::Transpose)
				la::Multiply<MatrixOperation::NoOp, MatrixOperation::Transpose>(out, Self(), rhs, alpha, beta);
			else
				la::Multiply<MatrixOperation::Transpose, MatrixOperation::Transpose>(out, Self(), rhs, alpha, beta);
			return;
		}

		ColumnWiseMatrix<ScalarType, DomainT> lhsContig(*this);
		ColumnWiseMatrix<ScalarType, DomainT> rhsContig(rhs);
		ColumnWiseMatrix<ScalarType, DomainT> outContig(out);
		lhsContig.Multiply(outContig, rhsContig, lhsOperation, rhsOperation, alpha, beta);
		out.CopyFrom(outContig);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OutMatT, MatrixExpression OtherMatT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::SubMultiply(OutMatT& out, const OtherMatT& rhs, const std::size_t nRowsA,
																										const std::size_t nColsA, const std::size_t nColsB,
																										const MatrixOperation lhsOperation, const MatrixOperation rhsOperation,
																										const ScalarType alpha, const ScalarType beta) const noexcept
		requires std::remove_cvref_t<OutMatT>::IsMutable
	{
		auto outSub = out.SubMatrix(0, nRowsA, 0, nColsB);
		const auto lhsSub = (lhsOperation == MatrixOperation::None) ? SubMatrix(0, nRowsA, 0, nColsA) : SubMatrix(0, nColsA, 0, nRowsA);
		const auto rhsSub = (rhsOperation == MatrixOperation::None) ? rhs.SubMatrix(0, nColsA, 0, nColsB) : rhs.SubMatrix(0, nColsB, 0, nColsA);
		lhsSub.Multiply(outSub, rhsSub, lhsOperation, rhsOperation, alpha, beta);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OutMatT, MatrixExpression OtherMatT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::SubMultiply(
		OutMatT& out, const OtherMatT& rhs, const std::size_t rowStartA, const std::size_t colStartA, const std::size_t nRowsA, const std::size_t nColsA,
		const std::size_t colStartB, const std::size_t nColsB, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const ScalarType alpha,
		const ScalarType beta) const noexcept
		requires std::remove_cvref_t<OutMatT>::IsMutable
	{
		auto outSub = out.SubMatrix(rowStartA, nRowsA, colStartB, nColsB);
		const auto lhsSub = SubMatrix(rowStartA, nRowsA, colStartA, nColsA);
		const auto rhsSub = rhs.SubMatrix(colStartA, nColsA, colStartB, nColsB);
		lhsSub.Multiply(outSub, rhsSub, lhsOperation, rhsOperation, alpha, beta);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::RandomUniform(const unsigned seed) noexcept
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
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 0; j < Cols(); ++j)
				Column(j).RandomUniform(seed + static_cast<unsigned>(j));
		}
		else
		{
			for (std::size_t i = 0; i < Rows(); ++i)
				Row(i).RandomUniform(seed + static_cast<unsigned>(i));
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::RandomGaussian(const unsigned seed) noexcept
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
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 0; j < Cols(); ++j)
				Column(j).RandomGaussian(seed + static_cast<unsigned>(j));
		}
		else
		{
			for (std::size_t i = 0; i < Rows(); ++i)
				Row(i).RandomGaussian(seed + static_cast<unsigned>(i));
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::RandomShuffleColumns(const unsigned seed) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			if (IsInnerContiguous())
			{
				if constexpr (OnHost<DomainT>())
					la::routines::host::RandShuffleColumns(Data(), Rows(), Cols(), LeadingDimension(), seed);
				else
					LA_CUDA_CHECK(la::routines::cuda::RandShuffleColumns(Data(), Rows(), Cols(), LeadingDimension(), seed));
				return Self();
			}
		}
		DenseMatrix<ScalarType, DomainT, MatrixLayout::ColumnMajor> tmp(*this);	 // LCOV_EXCL_LINE
		tmp.RandomShuffleColumns(seed);
		return CopyFrom(tmp);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OtherMatT>
	DerivedT& MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::RandomShuffleColumnsPair(OtherMatT& other, const unsigned seed) noexcept
		requires (IsMutable && std::remove_cvref_t<OtherMatT>::IsMutable)
	{
		if (Empty())
			return Self();
		if constexpr (LayoutT == MatrixLayout::ColumnMajor && std::remove_cvref_t<OtherMatT>::Layout == MatrixLayout::ColumnMajor)
		{
			if (IsInnerContiguous() && other.IsInnerContiguous())
			{
				if constexpr (OnHost<DomainT>())
					la::routines::host::RandShuffleColumnsPair(Data(), other.Data(), Rows(), other.Rows(), Cols(), LeadingDimension(), other.LeadingDimension(), seed);
				else
					LA_CUDA_CHECK(la::routines::cuda::RandShuffleColumnsPair(Data(), other.Data(), Rows(), other.Rows(), Cols(), LeadingDimension(), other.LeadingDimension(), seed));
				return Self();
			}
		}
		DenseMatrix<ScalarType, DomainT, MatrixLayout::ColumnMajor> tmpA(*this);	 // LCOV_EXCL_LINE
		DenseMatrix<ScalarType, DomainT, MatrixLayout::ColumnMajor> tmpB(other);
		tmpA.RandomShuffleColumnsPair(tmpB, seed);
		CopyFrom(tmpA);
		other.CopyFrom(tmpB);
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	typename MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ScalarType
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::AbsoluteMinimum() const noexcept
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
		ScalarType best = (LayoutT == MatrixLayout::ColumnMajor) ? Column(0).AbsoluteMinimum() : Row(0).AbsoluteMinimum();
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 1; j < Cols(); ++j)
				best = std::min(best, Column(j).AbsoluteMinimum());
		}
		else
		{
			for (std::size_t i = 1; i < Rows(); ++i)
				best = std::min(best, Row(i).AbsoluteMinimum());
		}
		return best;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	typename MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ScalarType
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::AbsoluteMaximum() const noexcept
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
		ScalarType best = (LayoutT == MatrixLayout::ColumnMajor) ? Column(0).AbsoluteMaximum() : Row(0).AbsoluteMaximum();
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 1; j < Cols(); ++j)
				best = std::max(best, Column(j).AbsoluteMaximum());
		}
		else
		{
			for (std::size_t i = 1; i < Rows(); ++i)
				best = std::max(best, Row(i).AbsoluteMaximum());
		}
		return best;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	typename MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ScalarType
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Minimum() const noexcept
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
		ScalarType best = (LayoutT == MatrixLayout::ColumnMajor) ? Column(0).Minimum() : Row(0).Minimum();
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 1; j < Cols(); ++j)
				best = std::min(best, Column(j).Minimum());
		}
		else
		{
			for (std::size_t i = 1; i < Rows(); ++i)
				best = std::min(best, Row(i).Minimum());
		}
		return best;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	typename MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ScalarType
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Maximum() const noexcept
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
		ScalarType best = (LayoutT == MatrixLayout::ColumnMajor) ? Column(0).Maximum() : Row(0).Maximum();
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 1; j < Cols(); ++j)
				best = std::max(best, Column(j).Maximum());
		}
		else
		{
			for (std::size_t i = 1; i < Rows(); ++i)
				best = std::max(best, Row(i).Maximum());
		}
		return best;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	typename MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ScalarType
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::Sum() const noexcept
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
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			for (std::size_t j = 0; j < Cols(); ++j)
				total += Column(j).Sum();
		}
		else
		{
			for (std::size_t i = 0; i < Rows(); ++i)
				total += Row(i).Sum();
		}
		return total;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	Vector<int, DomainT, ColsT> MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ColumnWiseArgAbsMinimum() const noexcept
	{
		Vector<int, DomainT, ColsT> out(Cols(), 0);
		ColumnWiseArgAbsMinimum(out);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression OutVecT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ColumnWiseArgAbsMinimum(OutVecT& out) const noexcept
		requires std::remove_cvref_t<OutVecT>::IsMutable
	{
		LA_ASSUME(out.Size() == Cols());
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			if (IsInnerContiguous() && out.IsContiguous())
			{
				if constexpr (OnHost<DomainT>())
					la::host::kernel::ColumnWiseArgAbsMinimum(out.Data(), Data(), Rows(), Cols(), LeadingDimension());
				else
					LA_CUDA_CHECK(la::routines::cuda::ColumnWiseArgAbsMin(out.Data(), Data(), Rows(), Cols(), LeadingDimension()));
				return;
			}
		}
		const DenseMatrix<ScalarType, DomainT, MatrixLayout::ColumnMajor> tmp(*this);
		Vector<int, DomainT> tmpOut(Cols(), 0);
		if constexpr (OnHost<DomainT>())
			la::host::kernel::ColumnWiseArgAbsMinimum(tmpOut.Data(), tmp.Data(), tmp.Rows(), tmp.Cols(), tmp.LeadingDimension());
		else
			LA_CUDA_CHECK(la::routines::cuda::ColumnWiseArgAbsMin(tmpOut.Data(), tmp.Data(), tmp.Rows(), tmp.Cols(), tmp.LeadingDimension()));
		out.CopyFrom(tmpOut);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	Vector<int, DomainT, ColsT> MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ColumnWiseArgAbsMaximum() const noexcept
	{
		Vector<int, DomainT, ColsT> out(Cols(), 0);
		ColumnWiseArgAbsMaximum(out);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression OutVecT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ColumnWiseArgAbsMaximum(OutVecT& out) const noexcept
		requires std::remove_cvref_t<OutVecT>::IsMutable
	{
		LA_ASSUME(out.Size() == Cols());
		if constexpr (LayoutT == MatrixLayout::ColumnMajor)
		{
			if (IsInnerContiguous() && out.IsContiguous())
			{
				if constexpr (OnHost<DomainT>())
					la::host::kernel::ColumnWiseArgAbsMaximum(out.Data(), Data(), Rows(), Cols(), LeadingDimension());
				else
					LA_CUDA_CHECK(la::routines::cuda::ColumnWiseArgAbsMax(out.Data(), Data(), Rows(), Cols(), LeadingDimension()));
				return;
			}
		}
		const DenseMatrix<ScalarType, DomainT, MatrixLayout::ColumnMajor> tmp(*this);
		Vector<int, DomainT> tmpOut(Cols(), 0);
		if constexpr (OnHost<DomainT>())
			la::host::kernel::ColumnWiseArgAbsMaximum(tmpOut.Data(), tmp.Data(), tmp.Rows(), tmp.Cols(), tmp.LeadingDimension());
		else
			LA_CUDA_CHECK(la::routines::cuda::ColumnWiseArgAbsMax(tmpOut.Data(), tmp.Data(), tmp.Rows(), tmp.Cols(), tmp.LeadingDimension()));
		out.CopyFrom(tmpOut);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OtherMatT>
	auto MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::operator+(const OtherMatT& rhs) const noexcept
	{
		return Add(rhs, MatrixOperation::None, MatrixOperation::None, ScalarType(1), ScalarType(1));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OtherMatT>
	auto MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::operator-(const OtherMatT& rhs) const noexcept
	{
		return Add(rhs, MatrixOperation::None, MatrixOperation::None, ScalarType(1), ScalarType(-1));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OtherMatT>
	auto MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::operator%(const OtherMatT& rhs) const noexcept
	{
		DenseMatrix<ScalarType, DomainT, LayoutT, RowsT, ColsT> ret(*this);
		ret.ElementWiseProduct(rhs, ScalarType(1));
		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	DenseMatrix<std::remove_const_t<T>, DomainT, LayoutT, RowsT, ColsT>
	MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::operator*(const ScalarType rhs) const noexcept
	{
		DenseMatrix<ScalarType, DomainT, LayoutT, RowsT, ColsT> ret(*this);
		ret.Scale(rhs);
		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<VectorExpression VecT>
	auto MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::operator*(const VecT& rhs) const noexcept
	{
		return Dot(rhs, MatrixOperation::None, ScalarType(1), ScalarType(0));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	template<MatrixExpression OtherMatT>
	auto MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::operator*(const OtherMatT& rhs) const noexcept
	{
		return Multiply(rhs, MatrixOperation::None, MatrixOperation::None, ScalarType(1), ScalarType(0));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::ToBinaryFile(const std::filesystem::path& file, const bool compressed,
																										const std::string& mode) const noexcept
	{
		const auto v = Get();
		if (!compressed)
			npypp::Save(file.c_str(), v, { Rows(), Cols() }, mode);
		else
			npypp::SaveCompressed(file.c_str(), v, { Rows(), Cols() }, mode);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	void MatrixBase<DerivedT, T, DomainT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>::FromBinaryFile(const std::filesystem::path& file, const bool compressed,
																										  const bool useMemoryMapping) noexcept
		requires IsMutable
	{
		npypp::MultiDimensionalArray<ScalarType> loaded;
		if (!compressed)
			loaded = npypp::LoadFull<ScalarType>(file.c_str(), useMemoryMapping);
		else
			loaded = npypp::LoadCompressedFull<ScalarType>(file.c_str()).begin()->second;

		LA_ASSUME(loaded.shape.size() == 2);
		if constexpr (DerivedT::IsView || RowsT != Dynamic || ColsT != Dynamic)
		{
			LA_ASSUME(Rows() == loaded.shape[0]);
			LA_ASSUME(Cols() == loaded.shape[1]);
			CopyFrom(loaded.data);
		}
		else
		{
			Self() = DerivedT(loaded.data, loaded.shape[0], loaded.shape[1]);
		}
	}
}	 // namespace la
