
#pragma once

#include "Dense/Tensor/Tensor.h"

namespace la
{
	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using DepthColumnRowTensor = Tensor<T, ProviderT, TensorLayout::DepthColumnRow, RowsT, ColsT, SlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic>
	using DepthColumnRowTensorView = TensorView<T, ProviderT, TensorLayout::DepthColumnRow, RowsT, ColsT, SlicesT>;
}	 // namespace la
