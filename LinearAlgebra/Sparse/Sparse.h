
#pragma once

#include "Vector/SparseVector.h"

#include "Matrix/SparseMatrix.h"
#include "Matrix/TridiagonalMatrix.h"

#include "Tensor/SparseTensor.h"
#include "Tensor/TridiagonalMatrixCollection.h"

#include "Blas/Level1.h"
#include "Blas/Level2.h"
#include "Blas/Level3.h"

#include "Blas/Tridiagonal/Level3.h"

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
#include "Solvers/ThomasTridiagonalSolver.h"

namespace la
{
	namespace host
	{
		template<typename T>
		using SparseVector = la::SparseVector<T, defaultHostDomain>;

		template<typename T>
		using SparseVectorView = la::SparseVectorView<T, defaultHostDomain>;

		template<typename T, SparseFormat Format = SparseFormat::CSR>
		using SparseMatrix = la::SparseMatrix<T, defaultHostDomain, Format>;

		template<typename T, SparseFormat Format = SparseFormat::CSR>
		using SparseMatrixView = la::SparseMatrixView<T, defaultHostDomain, Format>;

		template<typename T>
		using SparseTensor = la::SparseTensor<T, defaultHostDomain>;

		template<typename T>
		using SparseTensorView = la::SparseTensorView<T, defaultHostDomain>;

		template<typename T>
		using TridiagonalMatrix = la::TridiagonalMatrix<T, defaultHostDomain>;

		template<typename T>
		using StridedTridiagonalMatrices = la::StridedTridiagonalMatrices<T, defaultHostDomain>;

		template<typename T>
		using InterleavedTridiagonalMatrices = la::InterleavedTridiagonalMatrices<T, defaultHostDomain>;
	}	 // namespace host

	namespace device
	{
		template<typename T>
		using SparseVector = la::SparseVector<T, defaultDeviceDomain>;

		template<typename T>
		using SparseVectorView = la::SparseVectorView<T, defaultDeviceDomain>;

		template<typename T, SparseFormat Format = SparseFormat::CSR>
		using SparseMatrix = la::SparseMatrix<T, defaultDeviceDomain, Format>;

		template<typename T, SparseFormat Format = SparseFormat::CSR>
		using SparseMatrixView = la::SparseMatrixView<T, defaultDeviceDomain, Format>;

		template<typename T>
		using SparseTensor = la::SparseTensor<T, defaultDeviceDomain>;

		template<typename T>
		using SparseTensorView = la::SparseTensorView<T, defaultDeviceDomain>;

		template<typename T>
		using TridiagonalMatrix = la::TridiagonalMatrix<T, defaultDeviceDomain>;

		template<typename T>
		using StridedTridiagonalMatrices = la::StridedTridiagonalMatrices<T, defaultDeviceDomain>;

		template<typename T>
		using InterleavedTridiagonalMatrices = la::InterleavedTridiagonalMatrices<T, defaultDeviceDomain>;
	}	 // namespace device
}	 // namespace la
