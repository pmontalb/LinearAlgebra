
#pragma once

#include "SparseVector.h"
#include "SparseMatrix.h"

#define SETTER(NAMESPACE, ENUM)                                                                                                                                                                        \
	namespace NAMESPACE                                                                                                                                                                                \
	{                                                                                                                                                                                                  \
		template<typename T>                                                                                                                                                                           \
		using SparseVector = la::SparseVector<T, Provider::ENUM>;                                                                                                                                                  \
                                                                                                                                                                                                       \
		/* STL-like */                                                                                                                                                                                 \
		template<typename T>                                                                                                                                                                           \
		using sparse_vector = SparseVector<T>;                                                                                                                                                                      \
                                                                                                                                                                                                       \
		/* Eigen-like */                                                                                                                                                                               \
		template<typename T>                                                                                                                                                                           \
		using SparseVectorX = SparseVector<T>;                                                                                                                                                                     \
		using SparseVectorXd = SparseVector<double>;                                                                                                                                                               \
		using SparseVectorXf = SparseVector<float>;                                                                                                                                                                \
                                                                                                                                                                                                       \
		template<typename T>                                                                                                                                                                           \
		using SparseMatrix = la::SparseMatrix<T, Provider::ENUM>;                                                                                                                                                  \
                                                                                                                                                                                                       \
		/* STL-like */                                                                                                                                                                                 \
		template<typename T>                                                                                                                                                                           \
		using sparse_matrix = SparseMatrix<T>;                                                                                                                                                                      \
                                                                                                                                                                                                       \
		/* Eigen-like */                                                                                                                                                                               \
		template<typename T>                                                                                                                                                                           \
		using SparseMatrixX = SparseMatrix<T>;                                                                                                                                                                     \
		using SparseMatrixXd = SparseMatrix<double>;                                                                                                                                                               \
		using SparseMatrixXf = SparseMatrix<float>;                                                                                                                                                                \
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
}

#undef SETTER
