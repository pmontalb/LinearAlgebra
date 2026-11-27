
#pragma once

#include "Routines/Host/Kernels/Dense/Lapack/LapackExtensions.h"
#include "Utilities/Concepts.h"

#include <type_traits>

namespace la
{
	template<IsVector OutVecT, IsMatrix MatrixT, IsVector RhsVecT>
		requires (IsHostObject<OutVecT> && IsHostObject<MatrixT> && IsHostObject<RhsVecT> && std::remove_cvref_t<OutVecT>::IsMutable && std::remove_cvref_t<MatrixT>::StaticRows == 1
				  && std::remove_cvref_t<MatrixT>::StaticCols == 1)
	[[nodiscard]] constexpr bool Solve(OutVecT& x, const MatrixT& A, const RhsVecT& b) noexcept
	{
		return host::kernel::Solve1x1(x, A, b);
	}

	template<IsVector OutVecT, IsMatrix MatrixT, IsVector RhsVecT>
		requires (IsHostObject<OutVecT> && IsHostObject<MatrixT> && IsHostObject<RhsVecT> && std::remove_cvref_t<OutVecT>::IsMutable && std::remove_cvref_t<MatrixT>::StaticRows == 2
				  && std::remove_cvref_t<MatrixT>::StaticCols == 2)
	[[nodiscard]] constexpr bool Solve(OutVecT& x, const MatrixT& A, const RhsVecT& b) noexcept
	{
		return host::kernel::Solve2x2(x, A, b);
	}

	template<IsVector OutVecT, IsMatrix MatrixT, IsVector RhsVecT>
		requires (IsHostObject<OutVecT> && IsHostObject<MatrixT> && IsHostObject<RhsVecT> && std::remove_cvref_t<OutVecT>::IsMutable && std::remove_cvref_t<MatrixT>::StaticRows == 3
				  && std::remove_cvref_t<MatrixT>::StaticCols == 3)
	[[nodiscard]] constexpr bool Solve(OutVecT& x, const MatrixT& A, const RhsVecT& b) noexcept
	{
		return host::kernel::Solve3x3(x, A, b);
	}
}	 // namespace la
