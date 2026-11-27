
#pragma once

#include <cstdint>

namespace la
{
	enum class MatrixLayout : std::uint8_t
	{
		ColumnMajor = 0,
		RowMajor = 1,
		ColumnWise = ColumnMajor,
		RowWise = RowMajor
	};
}	 // namespace la
