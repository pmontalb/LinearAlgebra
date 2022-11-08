
#pragma once

#include "SparseVector.h"
#include "SparseMatrix.h"

#define SETTER(NAMESPACE, ENUM)                                                                                                                                                                        \
	namespace NAMESPACE                                                                                                                                                                                \
	{                                                                                                                                                                                                  \
		template<typename T>                                                                                                                                                                           \
		using SparseVector = la::SparseVector<T, ENUM>;                                                                                                                                                  \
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
		using SparseMatrix = la::SparseMatrix<T, ENUM>;                                                                                                                                                  \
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
	SETTER(mkl, Provider::Mkl)
	SETTER(opblas, Provider::OpenBlas)
	SETTER(cuda, Provider::cuBlas)

	// default cpu
	SETTER(cpu, Provider::Mkl)

	// default gpu
	SETTER(gpu, Provider::cuBlas)

	// chosen at cmake time
	SETTER(std, defaultProvider)
}

#undef SETTER
