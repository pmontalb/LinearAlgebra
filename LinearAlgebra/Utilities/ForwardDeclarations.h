
#pragma once

#include "../Dense/Enums/MatrixLayout.h"
#include "Enums/MemoryDomain.h"
#include "../Dense/Enums/TensorLayout.h"
#include "Utilities/Dimensions.h"

#include <cstddef>

namespace la
{
	template<typename T, MemoryDomain DomainT, std::size_t SizeT = Dynamic, std::size_t PaddedSizeT = Dynamic>
	class Vector;

	template<typename T, MemoryDomain DomainT, std::size_t SizeT = Dynamic, std::size_t StrideT = Dynamic>
	class VectorView;

	template<typename T, MemoryDomain DomainT, MatrixLayout LayoutT = MatrixLayout::ColumnMajor, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic,
			 std::size_t PaddedRowsT = Dynamic, std::size_t PaddedColsT = Dynamic>
	class DenseMatrix;

	template<typename T, MemoryDomain DomainT, MatrixLayout LayoutT = MatrixLayout::ColumnMajor, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic,
			 std::size_t RowStrideT = Dynamic, std::size_t ColStrideT = Dynamic>
	class DenseMatrixView;

	template<typename T, MemoryDomain DomainT, TensorLayout LayoutT = TensorLayout::RowColSlice, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic,
			 std::size_t SlicesT = Dynamic, std::size_t PaddedRowsT = Dynamic, std::size_t PaddedColsT = Dynamic, std::size_t PaddedSlicesT = Dynamic>
	class Tensor;

	template<typename T, MemoryDomain DomainT, TensorLayout LayoutT = TensorLayout::RowColSlice, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic,
			 std::size_t SlicesT = Dynamic, std::size_t StrideRowT = Dynamic, std::size_t StrideColT = Dynamic, std::size_t StrideSliceT = Dynamic>
	class TensorView;
}	 // namespace la
