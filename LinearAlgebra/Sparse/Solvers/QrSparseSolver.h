#pragma once

#include "Utilities/Assert.h"

#include "Dense/Vector/Vector.h"
#include "Sparse/Matrix/SparseMatrix.h"

namespace la
{
	template<typename T, Provider ProviderT>
	class QrSparseSolver final
	{
		static_assert(ProviderT == la::Provider::cuBlas, "Only cuBlas QR sparse solver is supported at the moment");

	public:
		bool Precompute(const SparseMatrix<T, ProviderT>& A) noexcept
		{
			_matrix = A.View();
			return true;
		}

		[[nodiscard]] Matrix<T, ProviderT> Solve(const MatrixView<const T, ProviderT>& b) noexcept
		{
			Matrix<T, ProviderT> x(b.Rows(), b.Cols());
			if (!Solve(x, b))
			{
				// LCOV_EXCL_START
				LA_FAIL();
				x = {};
				// LCOV_EXCL_STOP
			}
			return x;
		}

		bool Solve(Matrix<T, ProviderT>& x, const MatrixView<const T, ProviderT>& b) noexcept
		{
			return la::routines::SparseQrSolve<ProviderT>(_matrix.ValuesData(), _matrix.InnerIndicesData(), _matrix.OuterPointersData(), _matrix.Rows(), _matrix.NonZeroes(),
														  b.Data(), b.Cols(), b.LeadingDimension(), x.Data(), x.LeadingDimension());
		}

	private:
		SparseMatrixView<const T, ProviderT, SparseFormat::CSR> _matrix {};
	};
}	 // namespace la
