#pragma once

#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level2.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level3.h"

#include "Routines/Device/Kernels/Sparse/Blas/Tridiagonal/Level2.h"
#include "Routines/Device/Kernels/Sparse/Blas/Tridiagonal/Level3.h"

#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"
#include "Utilities/CompileTimeFor.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <type_traits>

namespace la
{
	template<bool Add = false>
	constexpr void Multiply(IsColumnWiseMatrix auto&& C, const IsTridiagonalMatrix auto& A, const IsColumnWiseMatrix auto& B) noexcept
	{
		using CType = std::remove_cvref_t<decltype(C)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(B)>;
		static_assert(CType::ProviderValue == AType::ProviderValue);
		static_assert(CType::ProviderValue == BType::ProviderValue);

		LA_ASSUME(C.Rows() == A.Rows());
		LA_ASSUME(C.Cols() == B.Cols());
		LA_ASSUME(A.Rows() == B.Rows());
		LA_ASSUME(A.Rows() >= 3);
		LA_ASSUME(C.Data() != B.Data());

		using RealT = std::decay_t<decltype(C(0, 0))>;
		const auto nRows = A.Rows();
		if constexpr (IsHostObject<CType>)
		{
			const auto nPaddedCols = std::min(C.PaddedCols(), B.PaddedCols());
			auto j = std::size_t { 0 };
			for (; j + host::kernel::detail::multiplyColumnBlockSize <= nPaddedCols; j += host::kernel::detail::multiplyColumnBlockSize)
			{
				std::array<RealT* __restrict, host::kernel::detail::multiplyColumnBlockSize> outColumns {};
				std::array<const RealT* __restrict, host::kernel::detail::multiplyColumnBlockSize> columns {};
				For<host::kernel::detail::multiplyColumnBlockSize>(
					[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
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
		else
			device::kernel::Multiply<Add>(C.Data(), C.LeadingDimension(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), B.Data(),
										  B.LeadingDimension(), nRows, C.Cols());
	}

	constexpr void MultiplyEqual(IsColumnWiseMatrix auto& BC, const IsTridiagonalMatrix auto& A) noexcept
	{
		using BCType = std::remove_cvref_t<decltype(BC)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		static_assert(BCType::ProviderValue == AType::ProviderValue);

		LA_ASSUME(BC.Rows() == A.Rows());
		LA_ASSUME(A.Rows() >= 3);

		using RealT = std::decay_t<decltype(BC(0, 0))>;
		const auto nRows = A.Rows();

		std::size_t j = 0;
		for (; j + host::kernel::detail::multiplyEqualColumnBlockSize <= BC.PaddedCols(); j += host::kernel::detail::multiplyEqualColumnBlockSize)
		{
			std::array<RealT* __restrict, host::kernel::detail::multiplyEqualColumnBlockSize> columns {};
			For<host::kernel::detail::multiplyEqualColumnBlockSize>([&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE { columns[k] = BC.Col(j + k).Data(); });
			host::kernel::MultiplyEqual(columns, A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), nRows);
		}

		for (; j < BC.Cols(); ++j)
			host::kernel::DotEqual(BC.Col(j).Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), nRows);
	}

	template<bool Add = false>
	constexpr void Multiply(IsRowWiseMatrix auto&& C, const IsTridiagonalMatrix auto& A, const IsRowWiseMatrix auto& B) noexcept
	{
		using CType = std::remove_cvref_t<decltype(C)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(B)>;
		static_assert(CType::ProviderValue == AType::ProviderValue);
		static_assert(CType::ProviderValue == BType::ProviderValue);

		LA_ASSUME(C.Rows() == A.Rows());
		LA_ASSUME(C.Cols() == B.Cols());
		LA_ASSUME(A.Rows() == B.Rows());
		LA_ASSUME(A.Rows() >= 3);
		LA_ASSUME(C.Data() != B.Data());

		host::kernel::MultiplyRowWise<Add>(C.Data(), B.Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), A.Rows(), C.Cols(),
										   std::min(C.PaddedCols(), B.PaddedCols()), C.LeadingDimension(), B.LeadingDimension());
	}

	constexpr void MultiplyEqual(IsRowWiseMatrix auto& BC, const IsTridiagonalMatrix auto& A) noexcept
	{
		using BCType = std::remove_cvref_t<decltype(BC)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		static_assert(BCType::ProviderValue == AType::ProviderValue);

		LA_ASSUME(BC.Rows() == A.Rows());
		LA_ASSUME(A.Rows() >= 3);

		host::kernel::MultiplyEqualRowWise(BC.Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), A.Rows(), BC.Cols(),
										   BC.PaddedCols(), BC.LeadingDimension());
	}

	constexpr void FusedMultiplyAdd(IsColumnWiseMatrix auto&& C, const IsTridiagonalMatrix auto& A, const IsColumnWiseMatrix auto& B) noexcept
	{
		Multiply<true>(C, A, B);
	}

	constexpr void FusedMultiplyAdd(IsRowWiseMatrix auto&& C, const IsTridiagonalMatrix auto& A, const IsRowWiseMatrix auto& B) noexcept
	{
		Multiply<true>(C, A, B);
	}
}	 // namespace la
