#pragma once

#include "Routines/Host/Kernels/Dense/Lapack/LapackExtensions.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"

#include <type_traits>

namespace la
{
	template<IsVector OutVecT, IsMatrix MatrixT, IsVector RhsVecT>
		requires (IsHostObject<OutVecT> && IsHostObject<MatrixT> && IsHostObject<RhsVecT> && std::remove_cvref_t<MatrixT>::StaticRows == 1
				  && std::remove_cvref_t<MatrixT>::StaticCols == 1)
	[[nodiscard]] constexpr bool Solve(OutVecT&& x, const MatrixT& A, const RhsVecT& b) noexcept
	{
		using OutT = std::remove_cvref_t<OutVecT>;
		using MatT = std::remove_cvref_t<MatrixT>;
		using RhsT = std::remove_cvref_t<RhsVecT>;
		static_assert(OutT::ProviderValue == MatT::ProviderValue);
		static_assert(OutT::ProviderValue == RhsT::ProviderValue);
		LA_ASSUME(x.Size() == 1);
		LA_ASSUME(b.Size() == 1);

		return host::kernel::Solve1x1(x.Data(), A.Data(), b.Data());
	}

	template<IsVector OutVecT, IsMatrix MatrixT, IsVector RhsVecT>
		requires (IsHostObject<OutVecT> && IsHostObject<MatrixT> && IsHostObject<RhsVecT> && std::remove_cvref_t<MatrixT>::StaticRows == 2
				  && std::remove_cvref_t<MatrixT>::StaticCols == 2)
	[[nodiscard]] constexpr bool Solve(OutVecT&& x, const MatrixT& A, const RhsVecT& b) noexcept
	{
		using OutT = std::remove_cvref_t<OutVecT>;
		using MatT = std::remove_cvref_t<MatrixT>;
		using RhsT = std::remove_cvref_t<RhsVecT>;
		static_assert(OutT::ProviderValue == MatT::ProviderValue);
		static_assert(OutT::ProviderValue == RhsT::ProviderValue);
		LA_ASSUME(x.Size() == 2);
		LA_ASSUME(b.Size() == 2);

		return host::kernel::Solve2x2(x.Data(), A.Data(), b.Data(), A.RowStride(), A.ColStride(), x.Stride(), b.Stride());
	}

	template<IsVector OutVecT, IsMatrix MatrixT, IsVector RhsVecT>
		requires (IsHostObject<OutVecT> && IsHostObject<MatrixT> && IsHostObject<RhsVecT> && std::remove_cvref_t<MatrixT>::StaticRows == 3
				  && std::remove_cvref_t<MatrixT>::StaticCols == 3)
	[[nodiscard]] constexpr bool Solve(OutVecT&& x, const MatrixT& A, const RhsVecT& b) noexcept
	{
		using OutT = std::remove_cvref_t<OutVecT>;
		using MatT = std::remove_cvref_t<MatrixT>;
		using RhsT = std::remove_cvref_t<RhsVecT>;
		static_assert(OutT::ProviderValue == MatT::ProviderValue);
		static_assert(OutT::ProviderValue == RhsT::ProviderValue);
		LA_ASSUME(x.Size() == 3);
		LA_ASSUME(b.Size() == 3);

		return host::kernel::Solve3x3(x.Data(), A.Data(), b.Data(), A.RowStride(), A.ColStride(), x.Stride(), b.Stride());
	}
}	 // namespace la
