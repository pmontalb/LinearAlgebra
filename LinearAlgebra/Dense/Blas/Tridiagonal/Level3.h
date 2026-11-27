#pragma once

#include "Utilities/Concepts.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level2.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level3.h"
#include "Utilities/CompileTimeFor.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <type_traits>

namespace la
{
	template<bool Add = false>
	SIMD_ALWAYS_INLINE constexpr void Multiply(IsColumnWiseMatrix auto&& C, const IsTridiagonalMatrix auto& A, const IsColumnWiseMatrix auto& B) noexcept
	{
		assert(C.Rows() == A.Rows());
		assert(C.Cols() == B.Cols());
		assert(A.Rows() == B.Rows());
		assert(A.Rows() >= 3);
		assert(C.Data() != B.Data());

		using RealT = std::decay_t<decltype(C(0, 0))>;
		const auto nPaddedCols = (std::min)(C.PaddedCols(), B.PaddedCols());
		const std::size_t nRows = A.Rows();

		std::size_t j = 0;
		for (; j + host::kernel::detail::multiplyColumnBlockSize <= nPaddedCols; j += host::kernel::detail::multiplyColumnBlockSize)
		{
			std::array<RealT* __restrict, host::kernel::detail::multiplyColumnBlockSize> outColumns {};
			std::array<const RealT* __restrict, host::kernel::detail::multiplyColumnBlockSize> columns {};
			For<host::kernel::detail::multiplyColumnBlockSize>(
				[&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE
				{
					outColumns[k] = C.Col(j + k).Data();
					columns[k] = B.Col(j + k).Data();
				});
			host::kernel::Multiply<Add>(outColumns, columns, A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), nRows);
		}

		for (; j < C.Cols(); ++j)
		{
			const std::array<RealT* __restrict, 1> outColumn { C.Col(j).Data() };
			const std::array<const RealT* __restrict, 1> column { B.Col(j).Data() };
			host::kernel::Multiply<Add>(outColumn, column, A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), nRows);
		}
	}

	SIMD_ALWAYS_INLINE constexpr void MultiplyEqual(IsColumnWiseMatrix auto& BC, const IsTridiagonalMatrix auto& A) noexcept
	{
		assert(BC.Rows() == A.Rows());
		assert(A.Rows() >= 3);

		using RealT = std::decay_t<decltype(BC(0, 0))>;
		const std::size_t nRows = A.Rows();

		std::size_t j = 0;
		for (; j + host::kernel::detail::multiplyEqualColumnBlockSize <= BC.PaddedCols(); j += host::kernel::detail::multiplyEqualColumnBlockSize)
		{
			std::array<RealT* __restrict, host::kernel::detail::multiplyEqualColumnBlockSize> columns {};
			For<host::kernel::detail::multiplyEqualColumnBlockSize>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { columns[k] = BC.Col(j + k).Data(); });
			host::kernel::MultiplyEqual(columns, A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), nRows);
		}

		for (; j < BC.Cols(); ++j)
			host::kernel::DotEqual(BC.Col(j).Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), nRows);
	}

	template<bool Add = false>
	SIMD_ALWAYS_INLINE constexpr void Multiply(IsRowWiseMatrix auto&& C, const IsTridiagonalMatrix auto& A, const IsRowWiseMatrix auto& B) noexcept
	{
		assert(C.Rows() == A.Rows());
		assert(C.Cols() == B.Cols());
		assert(A.Rows() == B.Rows());
		assert(A.Rows() >= 3);
		assert(C.Data() != B.Data());

		host::kernel::MultiplyRowWise<Add>(C.Data(), B.Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), A.Rows(), C.Cols(),
										   (std::min)(C.PaddedCols(), B.PaddedCols()), C.LeadingDimension(), B.LeadingDimension());
	}

	SIMD_ALWAYS_INLINE constexpr void MultiplyEqual(IsRowWiseMatrix auto& BC, const IsTridiagonalMatrix auto& A) noexcept
	{
		assert(BC.Rows() == A.Rows());
		assert(A.Rows() >= 3);

		host::kernel::MultiplyEqualRowWise(BC.Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), A.Rows(), BC.Cols(),
										   BC.PaddedCols(), BC.LeadingDimension());
	}

	SIMD_ALWAYS_INLINE constexpr void FusedMultiplyAdd(IsColumnWiseMatrix auto&& C, const IsTridiagonalMatrix auto& A, const IsColumnWiseMatrix auto& B) noexcept
	{
		Multiply<true>(C, A, B);
	}

	SIMD_ALWAYS_INLINE constexpr void FusedMultiplyAdd(IsRowWiseMatrix auto&& C, const IsTridiagonalMatrix auto& A, const IsRowWiseMatrix auto& B) noexcept
	{
		Multiply<true>(C, A, B);
	}
}	 // namespace la
