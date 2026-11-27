#pragma once

#include "../Dense/Enums/MatrixLayout.h"
#include "../Enums/Provider.h"
#include "../Sparse/Enums/SparseFormat.h"
#include "../Dense/Enums/TensorLayout.h"
#include "Dimensions.h"

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace la
{
	namespace detail
	{
		struct VectorBaseTag
		{
		};
		struct MatrixBaseTag
		{
		};
		struct TensorBaseTag
		{
		};
		struct SparseVectorBaseTag
		{
		};
		struct SparseMatrixBaseTag
		{
		};
		struct SparseTensorBaseTag
		{
		};
	}	 // namespace detail

	template<typename T>
	concept IsVector = std::is_base_of_v<detail::VectorBaseTag, std::remove_cvref_t<T>>;

	template<typename T>
	concept IsMatrix = std::is_base_of_v<detail::MatrixBaseTag, std::remove_cvref_t<T>>;

	template<typename T>
	concept IsColumnWiseMatrix = IsMatrix<T> && (std::remove_cvref_t<T>::Layout == MatrixLayout::ColumnMajor);

	template<typename T>
	concept IsRowWiseMatrix = IsMatrix<T> && (std::remove_cvref_t<T>::Layout == MatrixLayout::RowMajor);

	template<typename T>
	concept IsTensor = std::is_base_of_v<detail::TensorBaseTag, std::remove_cvref_t<T>>;

	template<typename T>
	concept IsSparseVector = std::is_base_of_v<detail::SparseVectorBaseTag, std::remove_cvref_t<T>>;

	template<typename T>
	concept IsSparseMatrix = std::is_base_of_v<detail::SparseMatrixBaseTag, std::remove_cvref_t<T>>;

	template<typename T>
	concept IsCsrMatrix = IsSparseMatrix<T> && (std::remove_cvref_t<T>::Format == SparseFormat::CSR);

	template<typename T>
	concept IsCscMatrix = IsSparseMatrix<T> && (std::remove_cvref_t<T>::Format == SparseFormat::CSC);

	template<typename T>
	concept IsSparseTensor = std::is_base_of_v<detail::SparseTensorBaseTag, std::remove_cvref_t<T>>;

	template<typename T>
	concept IsTridiagonalMatrix = requires(const std::remove_cvref_t<T>& data) {
		data.GetLowerDiagonal();
		data.GetDiagonal();
		data.GetUpperDiagonal();
	};

	template<typename T>
	concept VectorExpression = IsVector<T>;

	template<typename T>
	concept MatrixExpression = IsMatrix<T>;

	template<typename T>
	concept TensorExpression = IsTensor<T>;

	template<typename T>
	concept SparseVectorExpression = IsSparseVector<T>;

	template<typename T>
	concept SparseMatrixExpression = IsSparseMatrix<T>;

	template<typename T>
	concept SparseTensorExpression = IsSparseTensor<T>;

	template<typename T>
	concept IsHostObject = OnHost<std::remove_cvref_t<T>::ProviderValue>();

	template<typename T>
	concept IsDeviceObject = OnDevice<std::remove_cvref_t<T>::ProviderValue>();

	template<typename T>
	concept IsColumnWiseDeviceMatrix = IsDeviceObject<T> && IsColumnWiseMatrix<T>;

	template<typename T>
	concept IsValidMatrixLayoutForProvider = IsMatrix<T> && (IsHostObject<T> || IsColumnWiseMatrix<T>);
}	 // namespace la
