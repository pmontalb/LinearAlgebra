
#pragma once

#include "IDenseSolver.h"
#include "Vector.h"

#include <memory>

namespace la
{
	template<typename T, Provider ProviderT>
	class LuDenseSolver final: public IDenseSolver<T, ProviderT>
	{
		using Base = IDenseSolver<T, ProviderT>;

	public:
		bool Precompute(const Matrix<T, ProviderT>& matrix) noexcept override
		{
			if (!_luMatrices)
			{
				_luMatrices = std::make_unique<Matrix<T, ProviderT>>(matrix);
				assert(_pivot == nullptr);
				_pivot = std::make_unique<Vector<int, ProviderT>>(matrix.Rows());
			}
			else
			{
				_luMatrices->CopyFrom(matrix);
				assert(_pivot != nullptr);
			}

			// compute LU factorization
			return Base::LuFactorization(*_luMatrices, *_pivot);
		}

		bool Solve(Matrix<T, ProviderT>& rhs) noexcept override
		{
			return Base::LuSolve(*_luMatrices, rhs, *_pivot, MatrixOperation::None);
		}

	private:
		std::unique_ptr<Vector<int, ProviderT>> _pivot = nullptr;
		std::unique_ptr<Matrix<T, ProviderT>> _luMatrices = nullptr;
	};
}	 // namespace la
