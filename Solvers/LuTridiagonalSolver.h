
#pragma once

#include "ITridiagonalSolver.h"

namespace la
{
	template<typename T, Provider ProviderT>
	class LuTridiagonalSolver final: public ITridiagonalSolver<T, ProviderT>
	{
		using Base = IDenseSolver<T, ProviderT>;

	public:
		bool Precompute(const TridiagonalMatrix<T, ProviderT>& matrix) noexcept override
		{
			_buffer = matrix.GetBuffer();
			if constexpr (ProviderT == Provider::Mkl)
			{
				_luFactorization = matrix;
				if (_pivot.Empty())
				{
					_pivot = Vector<int, ProviderT>(matrix.Rows());

					// _workBuffer is the second upper diagonal in this case
					_workBuffer = Vector<T, ProviderT>(matrix.Rows());
				}

				return routines::mkl::LuFactorization(_luFactorization.GetBuffer(), _workBuffer.GetBuffer(), _pivot.GetBuffer());
			}
			else if constexpr (ProviderT == Provider::cuBlas)
			{
				return true;
			}
		}

		using ITridiagonalSolver<T, ProviderT>::Solve;
		bool SolveInPlace(Matrix<T, ProviderT>& x) noexcept
		{
			if constexpr (ProviderT == Provider::Mkl)
				return routines::mkl::LuSolve(_luFactorization.GetBuffer(), _workBuffer.GetBuffer(), x.GetBuffer(), _pivot.GetBuffer(), MatrixOperation::None);
			else if constexpr (ProviderT == Provider::cuBlas)
				return routines::cuda::LuSolve(x.GetBuffer(), _buffer, _workBuffer.GetBuffer(), MatrixOperation::None);
		}
		bool Solve(Matrix<T, ProviderT>& x, const Matrix<T, ProviderT>& b) noexcept override
		{
			x = b;
			return SolveInPlace(x);
		}

	private:
		static constexpr auto DomainT = DomainTypeTraits<T>::Domain;
		using TridiagonalMemoryTile = buffer::TridiagonalMemoryBuffer<ProviderT, DomainT>;
		TridiagonalMemoryTile _buffer{};

		// LU factorization
		TridiagonalMatrix<T, ProviderT> _luFactorization {};
		Vector<T, ProviderT> _workBuffer {};
		//

		Vector<int, ProviderT> _pivot {};
	};
}	 // namespace la
