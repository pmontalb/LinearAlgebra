#pragma once

#include "Utilities/Assert.h"

#include "Dense/Vector/Vector.h"
#include "Routines/Device/Backend/Sparse/Lapack/Lapack.h"
#include "Sparse/Matrix/SparseMatrix.h"

namespace la
{
	template<typename T, MemoryDomain DomainT = MemoryDomain::Device>
	class QrSparseSolver final
	{
		static_assert(DomainT == MemoryDomain::Device, "QrSparseSolver requires MemoryDomain::Device");

	public:
		bool Precompute(const SparseMatrix<T, DomainT>& A) noexcept
		{
			_matrix = A.View();
			return true;
		}

		[[nodiscard]] Matrix<T, DomainT> Solve(const MatrixView<const T, DomainT>& b) noexcept
		{
			Matrix<T, DomainT> x(b.Rows(), b.Cols());
			if (!Solve(x, b))
			// LCOV_EXCL_START
			{
				LA_FAIL();
				x = {};
			}
			// LCOV_EXCL_STOP
			return x;
		}

		bool Solve(Matrix<T, DomainT>& x, const MatrixView<const T, DomainT>& b) noexcept
		{
			if constexpr (OnHost<DomainT>())
				return false;
			else
				return la::routines::cuda::SparseQrSolve(_matrix.ValuesData(), _matrix.InnerIndicesData(), _matrix.OuterPointersData(), _matrix.Rows(),
														  _matrix.NonZeroes(), b.Data(), b.Cols(), b.LeadingDimension(), x.Data(), x.LeadingDimension());
		}

	private:
		SparseMatrixView<const T, DomainT, SparseFormat::CSR> _matrix {};
	};
}	 // namespace la
