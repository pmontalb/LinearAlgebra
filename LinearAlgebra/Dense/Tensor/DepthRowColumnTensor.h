
#pragma once

#include "Dense/Tensor/Tensor.h"

namespace la
{
	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using DepthRowColumnTensor = Tensor<T, ProviderT, TensorLayout::DepthRowColumn, RowsT, ColsT, SlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using DepthRowColumnTensorView = TensorView<T, ProviderT, TensorLayout::DepthRowColumn, RowsT, ColsT, SlicesT>;
}	 // namespace la
