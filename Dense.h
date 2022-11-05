
#pragma once

#include "Matrix.h"
#include "Vector.h"

#define SETTER(NAMESPACE, ENUM)                                                                                                                                                                        \
	namespace NAMESPACE                                                                                                                                                                                \
	{                                                                                                                                                                                                  \
		template<typename T>                                                                                                                                                                           \
		using Vector = la::Vector<T, ENUM>;                                                                                                                                                  \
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
		using Matrix = la::Matrix<T, ENUM>;                                                                                                                                                  \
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
