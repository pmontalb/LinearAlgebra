
#pragma once

#include "Utilities/Assert.h"
#include <iostream>

namespace la
{
	enum class SparseFormat
	{
		CSR = 0,
		CSC = 1
	};

	[[nodiscard]] consteval SparseFormat FlipSparseFormat(const SparseFormat format) noexcept
	{
		return format == SparseFormat::CSR ? SparseFormat::CSC : SparseFormat::CSR;
	}
}	 // namespace la

inline std::ostream& operator<<(std::ostream& os, const la::SparseFormat format)
{
	switch (format)
	{
		case la::SparseFormat::CSR:
			os << "CSR";
			break;
		case la::SparseFormat::CSC:
			os << "CSC";
			break;
		// LCOV_EXCL_START
		default:
			os << "?";
			LA_FAIL();
			break;
		// LCOV_EXCL_STOP
	}
	return os;
}
