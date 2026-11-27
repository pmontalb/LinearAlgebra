
#pragma once

#include "MatrixLayout.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace la
{
	// 3D memory order from fastest-varying (contiguous) to slowest-varying axis.
	enum class TensorLayout : std::uint8_t
	{
		RowColSlice = 0,	// row contiguous (rows, cols, slices) — Cube default
		ColRowSlice = 1,	// col contiguous (cols, rows, slices)
		RowSliceCol = 2,	// row contiguous (rows, slices, cols)
		SliceRowCol = 3,	// slice contiguous (slices, rows, cols)
		ColSliceRow = 4,	// col contiguous (cols, slices, rows)
		SliceColRow = 5,	// slice contiguous (slices, cols, rows)

		// Prototype-style slowest-to-fastest aliases
		DepthRowColumn = ColRowSlice,
		DepthColumnRow = RowColSlice,
		RowDepthColumn = ColSliceRow,
		RowColumnDepth = SliceColRow,
		ColumnDepthRow = RowSliceCol,
		ColumnRowDepth = SliceRowCol
	};

	template<TensorLayout LayoutT>
	struct TensorLayoutTraits;

	template<>
	struct TensorLayoutTraits<TensorLayout::RowColSlice>
	{
		static constexpr std::array<std::size_t, 3> Order { 0, 1, 2 };
		static constexpr MatrixLayout SliceMatrixLayout = MatrixLayout::ColumnMajor;
	};

	template<>
	struct TensorLayoutTraits<TensorLayout::ColRowSlice>
	{
		static constexpr std::array<std::size_t, 3> Order { 1, 0, 2 };
		static constexpr MatrixLayout SliceMatrixLayout = MatrixLayout::RowMajor;
	};

	template<>
	struct TensorLayoutTraits<TensorLayout::RowSliceCol>
	{
		static constexpr std::array<std::size_t, 3> Order { 0, 2, 1 };
		static constexpr MatrixLayout SliceMatrixLayout = MatrixLayout::ColumnMajor;
	};

	template<>
	struct TensorLayoutTraits<TensorLayout::SliceRowCol>
	{
		static constexpr std::array<std::size_t, 3> Order { 2, 0, 1 };
		static constexpr MatrixLayout SliceMatrixLayout = MatrixLayout::ColumnMajor;
	};

	template<>
	struct TensorLayoutTraits<TensorLayout::ColSliceRow>
	{
		static constexpr std::array<std::size_t, 3> Order { 1, 2, 0 };
		static constexpr MatrixLayout SliceMatrixLayout = MatrixLayout::RowMajor;
	};

	template<>
	struct TensorLayoutTraits<TensorLayout::SliceColRow>
	{
		static constexpr std::array<std::size_t, 3> Order { 2, 1, 0 };
		static constexpr MatrixLayout SliceMatrixLayout = MatrixLayout::RowMajor;
	};

	template<TensorLayout LayoutT>
	[[nodiscard]] constexpr std::array<std::size_t, 3> ComputeTensorStrides(const std::size_t paddedRows, const std::size_t paddedCols, const std::size_t paddedSlices) noexcept
	{
		constexpr auto order = TensorLayoutTraits<LayoutT>::Order;
		const std::array<std::size_t, 3> dims { paddedRows, paddedCols, paddedSlices };
		std::array<std::size_t, 3> strides {};
		strides[order[0]] = 1;
		strides[order[1]] = dims[order[0]];
		strides[order[2]] = dims[order[0]] * dims[order[1]];
		return strides;
	}
}	 // namespace la
