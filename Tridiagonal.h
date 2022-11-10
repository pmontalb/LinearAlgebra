
#pragma once

#include "TridiagonalMatrix.h"

#define SETTER(NAMESPACE, ENUM)                                                                                                                                                                        \
	namespace NAMESPACE                                                                                                                                                                                \
	{                                                                                                                                                                                                  \
		template<typename T>                                                                                                                                                                           \
		using TridiagonalMatrix = la::TridiagonalMatrix<T, ENUM>;                                                                                                                            \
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
	SETTER(mkl, Provider::Mkl)
	SETTER(opblas, Provider::OpenBlas)
	SETTER(cuda, Provider::cuBlas)

	// default cpu
	SETTER(cpu, Provider::Mkl)

	// default gpu
	SETTER(gpu, Provider::cuBlas)

	// chosen at cmake time
	SETTER(def, defaultProvider)
}

#undef SETTER
