
#pragma once

#include "Dense/Tensor/Tensor.h"

namespace la
{
	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using RowColumnDepthTensor = Tensor<T, ProviderT, TensorLayout::RowColumnDepth, RowsT, ColsT, SlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using RowColumnDepthTensorView = TensorView<T, ProviderT, TensorLayout::RowColumnDepth, RowsT, ColsT, SlicesT>;
}	 // namespace la
