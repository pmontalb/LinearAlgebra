
#pragma once

#include "Dense/Tensor/Tensor.h"

namespace la
{
	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using ColumnDepthRowTensor = Tensor<T, ProviderT, TensorLayout::ColumnDepthRow, RowsT, ColsT, SlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using ColumnDepthRowTensorView = TensorView<T, ProviderT, TensorLayout::ColumnDepthRow, RowsT, ColsT, SlicesT>;
}	 // namespace la
