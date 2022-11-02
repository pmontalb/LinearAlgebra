
#pragma once

#include "TridiagonalMatrix.h"

#define SETTER(NAMESPACE, ENUM)                                                                                                                                                                        \
	namespace NAMESPACE                                                                                                                                                                                \
	{                                                                                                                                                                                                  \
		template<typename T>                                                                                                                                                                           \
		using TridiagonalMatrix = la::TridiagonalMatrix<T, Provider::ENUM>;                                                                                                                            \
                                                                                                                                                                                                       \
		/* STL-like */                                                                                                                                                                                 \
		template<typename T>                                                                                                                                                                           \
		using tridiagonal_matrix = TridiagonalMatrix<T>;                                                                                                                                               \
                                                                                                                                                                                                       \
		/* Eigen-like */                                                                                                                                                                               \
		template<typename T>                                                                                                                                                                           \
		using TridiagonalMatrixX = TridiagonalMatrix<T>;                                                                                                                                               \
		using TridiagonalMatrixXd = TridiagonalMatrix<double>;                                                                                                                                         \
		using TridiagonalMatrixXf = TridiagonalMatrix<float>;                                                                                                                                          \
	}

// typedefs
namespace la
{
	SETTER(mkl, Mkl)
	SETTER(opblas, OpenBlas)
	SETTER(cuda, cuBlas)

	// TODO: default cpu
	SETTER(cpu, Mkl)

	// TODO: default gpu
	SETTER(gpu, cuBlas)
}	 // namespace la

#undef SETTER
