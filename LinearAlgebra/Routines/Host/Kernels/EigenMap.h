#pragma once

#include "Utilities/Concepts.h"
#include "Utilities/Config.h"
#include "Dense/Vector/Extent.h"

#ifndef LA_USE_EIGEN
	#error "Include this file only if you're using Eigen"
#endif

#include <cstddef>
#include <span>
#include <type_traits>

namespace la::host::detail
{
	// LCOV_EXCL_START
	[[nodiscard]] consteval int ToEigenExtent(const std::size_t extent) noexcept
	{
		return (extent == 0 || extent == std::dynamic_extent) ? Eigen::Dynamic : static_cast<int>(extent);
	}

	template<typename T>
	inline constexpr int eigenExtent = ToEigenExtent(staticExtent<T>);

	template<typename T>
	inline constexpr int eigenRowExtent = []() consteval
	{
		if constexpr (requires { std::remove_cvref_t<T>::rowExtent; })
			return ToEigenExtent(std::remove_cvref_t<T>::rowExtent);
		else
			return Eigen::Dynamic;
	}();

	template<typename T>
	inline constexpr int eigenColExtent = []() consteval
	{
		if constexpr (requires { std::remove_cvref_t<T>::colExtent; })
			return ToEigenExtent(std::remove_cvref_t<T>::colExtent);
		else
			return Eigen::Dynamic;
	}();

	template<typename T>
	inline constexpr int eigenLeadingDimensionExtent = []() consteval
	{
		if constexpr (requires { std::remove_cvref_t<T>::leadingDimensionExtent; })
			return ToEigenExtent(std::remove_cvref_t<T>::leadingDimensionExtent);
		else
			return Eigen::Dynamic;
	}();
	// LCOV_EXCL_STOP

	[[nodiscard]] inline auto EigenMap(IsVector auto&& x) noexcept
	{
		using ScalarT = std::remove_pointer_t<decltype(x.Data())>;
		using RawVectorT = Eigen::Matrix<std::remove_const_t<ScalarT>, eigenExtent<decltype(x)>, 1>;
		using StrideT = Eigen::InnerStride<Eigen::Dynamic>;
		using MapT = Eigen::Map<std::conditional_t<std::is_const_v<ScalarT>, const RawVectorT, RawVectorT>, Eigen::Unaligned, StrideT>;
		return MapT(x.Data(), static_cast<int>(x.Size()), StrideT(static_cast<int>(x.Stride())));
	}

	[[nodiscard]] inline auto EigenMap(IsMatrix auto&& A) noexcept
	{
		using MatrixT = std::remove_cvref_t<decltype(A)>;
		using ScalarT = std::remove_pointer_t<decltype(A.Data())>;
		constexpr auto rowWise = IsRowWiseMatrix<decltype(A)>;
		constexpr auto layout = rowWise ? Eigen::RowMajor : Eigen::ColMajor;

		constexpr auto rows = (!rowWise && eigenRowExtent<MatrixT> == 1 && eigenColExtent<MatrixT> != 1) ? Eigen::Dynamic : eigenRowExtent<MatrixT>;
		constexpr auto cols = (rowWise && eigenColExtent<MatrixT> == 1 && eigenRowExtent<MatrixT> != 1) ? Eigen::Dynamic : eigenColExtent<MatrixT>;

		using RawMatrixT = Eigen::Matrix<std::remove_const_t<ScalarT>, rows, cols, layout>;
		using StrideT = Eigen::OuterStride<eigenLeadingDimensionExtent<MatrixT>>;
		using MapT = Eigen::Map<std::conditional_t<std::is_const_v<ScalarT>, const RawMatrixT, RawMatrixT>, Eigen::Unaligned, StrideT>;
		return MapT(A.Data(), static_cast<int>(A.Rows()), static_cast<int>(A.Cols()), StrideT(static_cast<int>(A.LeadingDimension())));
	}
}	 // namespace la::host::detail
