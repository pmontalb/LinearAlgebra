
#pragma once

#include <cassert>
#include <iostream>

namespace la
{
	enum class MatrixOperation
	{
		None = 0,
		NoOp = 0,
		Transpose = 1
	};

	namespace detail
	{
		[[nodiscard]] constexpr MatrixOperation FlipMatrixOperation(const MatrixOperation op) noexcept
		{
			return op == MatrixOperation::None ? MatrixOperation::Transpose : MatrixOperation::None;
		}
	}	 // namespace detail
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
		// LCOV_EXCL_START
		default:
			os << "?";
			assert(false);
			break;
		// LCOV_EXCL_STOP
	}
	return os;
}
