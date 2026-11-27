
#pragma once

#include "Utilities/Concepts.h"
#include "Utilities/Dimensions.h"

#include <cassert>
#include <cstddef>
#include <type_traits>

namespace la
{
	template<typename T>
	inline constexpr std::size_t staticRowExtent = []() consteval
	{
		using CleanT = std::remove_cvref_t<T>;
		if constexpr (requires { CleanT::StaticRows; })
			return (CleanT::StaticRows == 0) ? Dynamic : CleanT::StaticRows;
		else
			return Dynamic;
	}();

	template<typename T>
	inline constexpr std::size_t staticColExtent = []() consteval
	{
		using CleanT = std::remove_cvref_t<T>;
		if constexpr (requires { CleanT::StaticCols; })
			return (CleanT::StaticCols == 0) ? Dynamic : CleanT::StaticCols;
		else
			return Dynamic;
	}();

	template<typename T>
	inline constexpr std::size_t staticLeadingDimensionExtent = []() consteval
	{
		using CleanT = std::remove_cvref_t<T>;
		if constexpr (requires { CleanT::StaticPaddedRows; CleanT::StaticPaddedCols; CleanT::Layout; })
		{
			if constexpr (CleanT::Layout == MatrixLayout::ColumnMajor)
				return (CleanT::StaticPaddedRows == 0) ? Dynamic : CleanT::StaticPaddedRows;
			else
				return (CleanT::StaticPaddedCols == 0) ? Dynamic : CleanT::StaticPaddedCols;
		}
		else
			return Dynamic;
	}();

	[[nodiscard]] constexpr std::size_t CommonRows(const IsMatrix auto& A) noexcept
	{
		using MatT = std::remove_cvref_t<decltype(A)>;
		if constexpr (staticRowExtent<MatT> != Dynamic)
			return staticRowExtent<MatT>;
		else
			return A.Rows();
	}

	[[nodiscard]] constexpr std::size_t CommonCols(const IsMatrix auto& A) noexcept
	{
		using MatT = std::remove_cvref_t<decltype(A)>;
		if constexpr (staticColExtent<MatT> != Dynamic)
			return staticColExtent<MatT>;
		else
			return A.Cols();
	}

	[[nodiscard]] constexpr std::size_t CommonLeadingDimension(const IsMatrix auto& A) noexcept
	{
		using MatT = std::remove_cvref_t<decltype(A)>;
		if constexpr (staticLeadingDimensionExtent<MatT> != Dynamic)
			return staticLeadingDimensionExtent<MatT>;
		else
			return A.LeadingDimension();
	}
}	 // namespace la
