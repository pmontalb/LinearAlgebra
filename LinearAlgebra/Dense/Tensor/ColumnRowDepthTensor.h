
#pragma once

#include "Dense/Tensor/Tensor.h"

namespace la
{
	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using ColumnRowDepthTensor = Tensor<T, ProviderT, TensorLayout::ColumnRowDepth, RowsT, ColsT, SlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using ColumnRowDepthTensorView = TensorView<T, ProviderT, TensorLayout::ColumnRowDepth, RowsT, ColsT, SlicesT>;
}	 // namespace la
