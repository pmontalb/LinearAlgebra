
#pragma once

#include "Matrix.h"
#include "Vector.h"

#define SETTER(NAMESPACE, ENUM)                                                                                                                                                                        \
	namespace NAMESPACE                                                                                                                                                                                \
	{                                                                                                                                                                                                  \
		template<typename T>                                                                                                                                                                           \
		using Vector = la::Vector<T, Provider::ENUM>;                                                                                                                                                  \
                                                                                                                                                                                                       \
		/* STL-like */                                                                                                                                                                                 \
		template<typename T>                                                                                                                                                                           \
		using vector = Vector<T>;                                                                                                                                                                      \
                                                                                                                                                                                                       \
		/* Eigen-like */                                                                                                                                                                               \
		template<typename T>                                                                                                                                                                           \
		using VectorX = Vector<T>;                                                                                                                                                                     \
		using VectorXd = Vector<double>;                                                                                                                                                               \
		using VectorXf = Vector<float>;                                                                                                                                                                \
                                                                                                                                                                                                       \
		template<typename T>                                                                                                                                                                           \
		using Matrix = la::Matrix<T, Provider::ENUM>;                                                                                                                                                  \
                                                                                                                                                                                                       \
		/* STL-like */                                                                                                                                                                                 \
		template<typename T>                                                                                                                                                                           \
		using matrix = Matrix<T>;                                                                                                                                                                      \
                                                                                                                                                                                                       \
		/* Eigen-like */                                                                                                                                                                               \
		template<typename T>                                                                                                                                                                           \
		using MatrixX = Matrix<T>;                                                                                                                                                                     \
		using MatrixXd = Matrix<double>;                                                                                                                                                               \
		using MatrixXf = Matrix<float>;                                                                                                                                                                \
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
