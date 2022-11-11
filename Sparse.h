
#pragma once

#include "SparseCube.h"
#include "SparseMatrix.h"
#include "SparseVector.h"

#define SETTER(NAMESPACE, ENUM)                                                                                                                                                                        \
	namespace NAMESPACE                                                                                                                                                                                \
	{                                                                                                                                                                                                  \
		template<typename T>                                                                                                                                                                           \
		using SparseVector = la::SparseVector<T, ENUM>;                                                                                                                                                \
                                                                                                                                                                                                       \
		/* STL-like */                                                                                                                                                                                 \
		template<typename T>                                                                                                                                                                           \
		using sparse_vector = SparseVector<T>;                                                                                                                                                         \
                                                                                                                                                                                                       \
		/* Eigen-like */                                                                                                                                                                               \
		template<typename T>                                                                                                                                                                           \
		using SparseVectorX = SparseVector<T>;                                                                                                                                                         \
		using SparseVectorXd = SparseVector<double>;                                                                                                                                                   \
		using SparseVectorXf = SparseVector<float>;                                                                                                                                                    \
                                                                                                                                                                                                       \
		template<typename T>                                                                                                                                                                           \
		using SparseMatrix = la::SparseMatrix<T, ENUM>;                                                                                                                                                \
                                                                                                                                                                                                       \
		/* STL-like */                                                                                                                                                                                 \
		template<typename T>                                                                                                                                                                           \
		using sparse_matrix = SparseMatrix<T>;                                                                                                                                                         \
                                                                                                                                                                                                       \
		/* Eigen-like */                                                                                                                                                                               \
		template<typename T>                                                                                                                                                                           \
		using SparseMatrixX = SparseMatrix<T>;                                                                                                                                                         \
		using SparseMatrixXd = SparseMatrix<double>;                                                                                                                                                   \
		using SparseMatrixXf = SparseMatrix<float>;                                                                                                                                                    \
                                                                                                                                                                                                       \
		template<typename T>                                                                                                                                                                           \
		using SparseCube = la::SparseCube<T, ENUM>;                                                                                                                                                    \
                                                                                                                                                                                                       \
		/* STL-like */                                                                                                                                                                                 \
		template<typename T>                                                                                                                                                                           \
		using sparse_cube = SparseCube<T>;                                                                                                                                                             \
                                                                                                                                                                                                       \
		/* Eigen-like */                                                                                                                                                                               \
		template<typename T>                                                                                                                                                                           \
		using SparseCubeX = SparseCube<T>;                                                                                                                                                             \
		using SparseCubeXd = SparseCube<double>;                                                                                                                                                       \
		using SparseCubeXf = SparseCube<float>;                                                                                                                                                        \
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
