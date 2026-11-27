
#pragma once

#include "Dense/Tensor/Tensor.h"

namespace la
{
	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using RowDepthColumnTensor = Tensor<T, ProviderT, TensorLayout::RowDepthColumn, RowsT, ColsT, SlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using RowDepthColumnTensorView = TensorView<T, ProviderT, TensorLayout::RowDepthColumn, RowsT, ColsT, SlicesT>;
}	 // namespace la
