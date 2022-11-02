
#pragma once

#include "SparseMatrix.h"
#include "Vector.h"

namespace la
{
	// solve A * x = b where A is sparse
	template<typename T, Provider ProviderT>
	class ISparseSolver
	{
	public:
		virtual ~ISparseSolver() noexcept = default;
		virtual bool Precompute(const SparseMatrix<T, ProviderT>& A) noexcept = 0;
		virtual bool Solve(Matrix<T, ProviderT>& x, const Matrix<T, ProviderT>& b) noexcept = 0;
		[[nodiscard]] Matrix<T, ProviderT> Solve(const Matrix<T, ProviderT>& b) noexcept
		{
			Matrix<T, ProviderT> x(b.Rows(), b.Cols());
			if (!Solve(x, b))
			{
				assert(false);
				return {};
			}

			return x;
		}
	};
}
