
#pragma once

#include <iostream>
#include "Utilities/Assert.h"

namespace la
{
	enum class LinearSystemSolverType
	{
		Null,
		Lu,
		Qr
	};
}	 // namespace la

[[nodiscard]] inline std::ostream& operator<<(std::ostream& os, const la::LinearSystemSolverType type)
{
	switch (type)
	{
		case la::LinearSystemSolverType::Null:
			os << "Null";
			break;
		case la::LinearSystemSolverType::Lu:
			os << "LU";
			break;
		case la::LinearSystemSolverType::Qr:
			os << "QR";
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
