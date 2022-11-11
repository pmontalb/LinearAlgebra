
#pragma once

#include "TridiagonalMatrix.h"
#include "TridiagonalMatrixCollection.h"

#define SETTER(NAMESPACE, ENUM)                                                                                                                                                                        \
	namespace NAMESPACE                                                                                                                                                                                \
	{                                                                                                                                                                                                  \
		template<typename T>                                                                                                                                                                           \
		using TridiagonalMatrix = la::TridiagonalMatrix<T, ENUM>;                                                                                                                                      \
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
                                                                                                                                                                                                       \
		template<typename T>                                                                                                                                                                           \
		using StridedTridiagonalMatrices = la::StridedTridiagonalMatrices<T, ENUM>;                                                                                                                    \
                                                                                                                                                                                                       \
		/* STL-like */                                                                                                                                                                                 \
		template<typename T>                                                                                                                                                                           \
		using strided_tridiagonal_matrices = StridedTridiagonalMatrices<T>;                                                                                                                            \
                                                                                                                                                                                                       \
		/* Eigen-like */                                                                                                                                                                               \
		template<typename T>                                                                                                                                                                           \
		using StridedTridiagonalMatricesX = StridedTridiagonalMatrices<T>;                                                                                                                             \
		using StridedTridiagonalMatricesXd = StridedTridiagonalMatrices<double>;                                                                                                                       \
		using StridedTridiagonalMatricesXf = StridedTridiagonalMatrices<float>;                                                                                                                        \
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
}	 // namespace la

#undef SETTER
