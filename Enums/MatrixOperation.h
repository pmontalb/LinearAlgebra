
#pragma once

#include <cassert>
#include <iostream>

namespace la
{
	enum class MatrixOperation
	{
		None = 0,
		Transpose = 1
	};
}	 // namespace la

[[nodiscard]] inline std::ostream& operator<<(std::ostream& os, const la::MatrixOperation op)
{
	switch (op)
	{
		case la::MatrixOperation::None:
			os << "None";
			break;
		case la::MatrixOperation::Transpose:
			os << "Transpose";
			break;
		default:
			os << "?";
			assert(false);
			break;
	}
	return os;
}
