
#pragma once

#include "ISparseSolver.h"

#ifndef LA_USE_MKL
	#error "Only MKL PARDISO is supported at the moment"
#endif

#include "Routines/Vendors/MklWrappers.h"

#include <thread>

namespace la
{
	// http://cali2.unilim.fr/intel-xe/mkl/mklman/GUID-431916D5-B76D-48A1-ABB5-1A0613FDC0FA.htm
	template<typename T, Provider ProviderT>
	class PardisoLuSparseSolver final: public ISparseSolver<T, ProviderT>
	{
		static_assert(ProviderT == la::Provider::Mkl, "Only MKL PARDISO is supported at the moment");

	public:
		PardisoLuSparseSolver() { SetUp(); }
		PardisoLuSparseSolver(const PardisoLuSparseSolver&) = delete;
		PardisoLuSparseSolver(PardisoLuSparseSolver&&) = default;
		PardisoLuSparseSolver& operator=(const PardisoLuSparseSolver&) = delete;
		PardisoLuSparseSolver& operator=(PardisoLuSparseSolver&&) = default;

		bool Precompute(const SparseMatrix<T, ProviderT>& A) noexcept override
		{
			assert(!A.Empty());
			_matrixBuffer = A.GetBuffer();
			TearDown();
			_permutations = Vector<int, ProviderT>(A.Rows(), 0);

			return la::routines::mkl::PardisoLuFactorization(_pardisoHandle, _matrixBuffer, _permutations.GetBuffer(), _pardisoParameters);
		}

		using ISparseSolver<T, ProviderT>::Solve;
		bool Solve(Matrix<T, ProviderT>& x, const Matrix<T, ProviderT>& b) noexcept override
		{
			assert(!x.Empty());
			assert(!b.Empty());
			// factorization hasn't been computed
			if (_pardisoParameters[0] == 0)
				return false;

			return la::routines::mkl::PardisoLuSolve(_pardisoHandle, _matrixBuffer, const_cast<Matrix<T, ProviderT>&>(b).GetBuffer(), x.GetBuffer(), _permutations.GetBuffer(), _pardisoParameters);
		}

	private:
		void SetUp() noexcept
		{
			std::memset(_pardisoHandle, 0, std::size(_pardisoHandle));

			// www.intel.com/content/www/us/en/develop/documentation/onemkl-developer-reference-c/top/sparse-solver-routines/onemkl-pardiso-parallel-direct-sparse-solver-iface/pardiso-iparm-parameter.html
			_pardisoParameters[0] = 1;		   // Do not use the default configuration
			_pardisoParameters[1] = 0;		   // use minimum degree algorithm for the ordering
			_pardisoParameters[2] = 0;		   // Reserved. Set to zero
			_pardisoParameters[3] = 0;		   // No iterative-direct algorithm
			_pardisoParameters[4] = 0;		   // No user fill-in reducing permutation
			_pardisoParameters[5] = 0;		   // Write solution into x, b is left unchanged
			_pardisoParameters[6] = 0;		   // Output: Number of iterative refinement steps performed
			_pardisoParameters[7] = 0;		   // Max numbers of iterative refinement steps (use 0 for automatically performing 2 iters)
			_pardisoParameters[8] = 0;		   // Default checks are used to determine when to stop the iterative refinements
			if constexpr (std::is_same_v<T, float>)
				_pardisoParameters[9] = 3;	   // Perturb the pivot elements with 1e-3
			else if constexpr (std::is_same_v<T, double>)
				_pardisoParameters[9] = 13;	   // Perturb the pivot elements with 1e-13
			else
				StaticAssertFail<T>();
			_pardisoParameters[9] = 3;		   // Perturb the pivot elements with 1E-13
			_pardisoParameters[10] = 1;		   // Enable scaling for non-symmetric matrices by default
			_pardisoParameters[11] = 0;		   // Do not transpose A
			_pardisoParameters[12] = 1;		   // Enable matching for non-symmetric matrices by default
			_pardisoParameters[13] = 0;		   // Output: Number of perturbed pivots
			_pardisoParameters[14] = 0;		   // Output: Peak memory on symbolic factorization
			_pardisoParameters[15] = 0;		   // Output: Permanent memory on symbolic factorization
			_pardisoParameters[16] = 0;		   // Output: Size of factors/Peak memory on numerical factorization and solution
			_pardisoParameters[17] = 1;		   // Input/Output: Disable reporting - Report the number of non-zero elements in the factors
			_pardisoParameters[18] = 1;		   // Input/Output: Disable reporting - Report number of floating point operations that are necessary to factor the matrix A
			_pardisoParameters[19] = 0;		   // Output: Numbers of CG Iterations
			_pardisoParameters[20] = 0;		   // Apply 1x1 diagonal pivoting during the factorization process.
			_pardisoParameters[21] = 0;		   // Output: Number of positive eigenvalues
			_pardisoParameters[22] = 0;		   // Output: Number of negative eigenvalues
			_pardisoParameters[23] = 0;		   // Two-level factorization algorithm
			_pardisoParameters[24] = 0;		   // Parallel algorithm for the solve step.
			_pardisoParameters[25] = 0;		   // Reserved. Set to zero
			_pardisoParameters[26] = 0;		   // No matrix checker
			if constexpr (std::is_same_v<T, float>)
				_pardisoParameters[27] = 1;	   // Single precision
			else if constexpr (std::is_same_v<T, double>)
				_pardisoParameters[27] = 0;	   // Double precision
			else
				StaticAssertFail<T>();
			_pardisoParameters[28] = 0;	   // Reserved. Set to zero
			_pardisoParameters[29] = 0;	   // Output: Number of zero or negative pivots.
			_pardisoParameters[30] = 0;	   // Disable any pattern on the rhs
			_pardisoParameters[31] = 0;	   // Reserved. Set to zero
			_pardisoParameters[32] = 0;	   // Reserved. Set to zero
			_pardisoParameters[33] = 0;	   // Default CNR setting
			_pardisoParameters[34] = 1;	   // C-style indexing
			_pardisoParameters[35] = 0;	   // Do not compute Schur complement
			_pardisoParameters[36] = 0;	   // Use CSR format
			_pardisoParameters[37] = 0;	   // Reserved. Set to zero
			_pardisoParameters[38] = 0;	   // Do not accelerate factorization for multiple matrices with identical structure
			_pardisoParameters[39] = 0;	   // Reserved. Set to zero
			_pardisoParameters[40] = 0;	   // Reserved. Set to zero
			_pardisoParameters[41] = 0;	   // Reserved. Set to zero
			_pardisoParameters[42] = 0;	   // Do not compute the diagonal of inverse matrix

			// Reserved. Set to zero
			for (std::size_t i = 43; i <= 54; ++i)
				_pardisoParameters[i] = 0;

			_pardisoParameters[55] = 0;	   // No diagonal and pivot control
			_pardisoParameters[56] = 0;	   // Reserved. Set to zero
			_pardisoParameters[57] = 0;	   // Reserved. Set to zero
			_pardisoParameters[58] = 0;	   // Reserved. Set to zero
			_pardisoParameters[59] = 0;	   // Use In-Core mode
			_pardisoParameters[60] = 0;	   // Reserved. Set to zero
			_pardisoParameters[61] = 0;	   // Reserved. Set to zero
			_pardisoParameters[62] = 0;	   // Output: In Out-Of-Core mode computes the minimum memory requirement
			_pardisoParameters[63] = 0;	   // Reserved. Set to zero
		}

		void TearDown() noexcept
		{
			static constexpr auto type = 11;	// real and non-symmetric
			la::routines::mkl::PardisoTearDown(_pardisoHandle, _permutations.GetBuffer(), type, static_cast<int>(_permutations.Size()), _pardisoParameters);
		}

	private:
		static constexpr auto bufferDimension = 64;
		void* _pardisoHandle[bufferDimension] {};
		std::array<int, bufferDimension> _pardisoParameters {};

		Vector<int, ProviderT> _permutations {};
		buffer::SparseMemoryTile<ProviderT, DomainTypeTraits<T>::Domain> _matrixBuffer {};
	};
}	 // namespace la
