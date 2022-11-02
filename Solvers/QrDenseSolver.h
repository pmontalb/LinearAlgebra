
#pragma once

#include "IDenseSolver.h"
#include "Vector.h"

#include <memory>

namespace la
{
	template<typename T, Provider ProviderT>
	class QrDenseSolver final: public IDenseSolver<T, ProviderT>
	{
		using Base = IDenseSolver<T, ProviderT>;

	public:
		bool Precompute(const Matrix<T, ProviderT>& matrix) noexcept override
		{
			if (!_qrMatrices)
			{
				_qrMatrices = std::make_unique<Matrix<T, ProviderT>>(matrix);

				assert(_tau == nullptr);
				_tau = std::make_unique<Vector<T, ProviderT>>(matrix.Rows());
			}
			else
			{
				_qrMatrices->CopyFrom(matrix);
				assert(_tau != nullptr);
			}

			// compute QR factorization
			return Base::QrFactorization(*_qrMatrices, *_tau);
		}

		using IDenseSolver<T, ProviderT>::Solve;
		bool SolveInPlace(Matrix<T, ProviderT>& rhs) noexcept
		{
			return Base::QrSolve(*_qrMatrices, rhs, *_tau, MatrixOperation::None);
		}
		bool Solve(Matrix<T, ProviderT>& x, const Matrix<T, ProviderT>& b) noexcept override
		{
			x.CopyFrom(b);
			return SolveInPlace(x);
		}

	private:
		/*
		 * The matrix Q is represented as a product of elementary reflectors
			Q = H(1) H(2) . . . H(k), where k = min(m,n).
			Each H(i) has the form
				H(i) = I - tau * v * v**T
		 * */
		std::unique_ptr<Vector<T, ProviderT>> _tau = nullptr;
		std::unique_ptr<Matrix<T, ProviderT>> _qrMatrices = nullptr;
	};
}	 // namespace la
