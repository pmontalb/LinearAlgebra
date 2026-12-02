
#pragma once

#include "Vector/SparseVector.h"

#include "Matrix/SparseMatrix.h"
#include "Matrix/TridiagonalMatrix.h"

#include "Tensor/SparseTensor.h"
#include "Tensor/TridiagonalMatrixCollection.h"

#include "Blas/Level1.h"
#include "Blas/Level2.h"
#include "Blas/Level3.h"

#include "Lapack/Lapack.h"

#ifdef LA_USE_CUDA
	#include "Solvers/QrSparseSolver.h"
#endif
#include "Solvers/BatchedTridiagonalSolver.h"
#include "Solvers/BiCgStabSolver.h"
#include "Solvers/BurnAtBothEndsTridiagonalSolver.h"
#include "Solvers/CgSolver.h"
#include "Solvers/CyclicTridiagonalSolver.h"
#ifdef LA_USE_MKL
	#include "Solvers/PardisoLuSparseSolver.h"
#endif
#include "Solvers/TridiagonalSolver.h"

namespace la
{
	namespace host
	{
		template<typename T>
		using SparseVector = la::SparseVector<T, defaultHostProvider>;

		template<typename T>
		using SparseVectorView = la::SparseVectorView<T, defaultHostProvider>;

		template<typename T, SparseFormat Format = SparseFormat::CSR>
		using SparseMatrix = la::SparseMatrix<T, defaultHostProvider, Format>;

		template<typename T, SparseFormat Format = SparseFormat::CSR>
		using SparseMatrixView = la::SparseMatrixView<T, defaultHostProvider, Format>;

		template<typename T>
		using SparseTensor = la::SparseTensor<T, defaultHostProvider>;

		template<typename T>
		using SparseTensorView = la::SparseTensorView<T, defaultHostProvider>;

		template<typename T>
		using TridiagonalMatrix = la::TridiagonalMatrix<T, defaultHostProvider>;

		template<typename T>
		using StridedTridiagonalMatrices = la::StridedTridiagonalMatrices<T, defaultHostProvider>;

		template<typename T>
		using InterleavedTridiagonalMatrices = la::InterleavedTridiagonalMatrices<T, defaultHostProvider>;
	}	 // namespace host

	namespace device
	{
		template<typename T>
		using SparseVector = la::SparseVector<T, defaultDeviceProvider>;

		template<typename T>
		using SparseVectorView = la::SparseVectorView<T, defaultDeviceProvider>;

		template<typename T, SparseFormat Format = SparseFormat::CSR>
		using SparseMatrix = la::SparseMatrix<T, defaultDeviceProvider, Format>;

		template<typename T, SparseFormat Format = SparseFormat::CSR>
		using SparseMatrixView = la::SparseMatrixView<T, defaultDeviceProvider, Format>;

		template<typename T>
		using SparseTensor = la::SparseTensor<T, defaultDeviceProvider>;

		template<typename T>
		using SparseTensorView = la::SparseTensorView<T, defaultDeviceProvider>;

		template<typename T>
		using TridiagonalMatrix = la::TridiagonalMatrix<T, defaultDeviceProvider>;

		template<typename T>
		using StridedTridiagonalMatrices = la::StridedTridiagonalMatrices<T, defaultDeviceProvider>;

		template<typename T>
		using InterleavedTridiagonalMatrices = la::InterleavedTridiagonalMatrices<T, defaultDeviceProvider>;
	}	 // namespace device
}	 // namespace la
