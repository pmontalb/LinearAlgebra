
#pragma once

#include "ITridiagonalSolver.h"

namespace la
{
	template<typename T, Provider ProviderT>
	class ThomasTridiagonalSolver final: public ITridiagonalSolver<T, ProviderT>
	{
		using Base = ITridiagonalSolver<T, ProviderT>;
	public:
		bool Precompute(const TridiagonalMatrix<T, ProviderT>& A) noexcept override
		{
			_buffer = A.GetBuffer();
			_workBuffer = Vector<T, ProviderT>(A.Rows());
			return true;
		}

		using ITridiagonalSolver<T, ProviderT>::Solve;
		bool Solve(Matrix<T, ProviderT>& x, const Matrix<T, ProviderT>& b) noexcept override
		{
			return Base::ThomasAlgorithm(x, _buffer, b, _workBuffer, MatrixOperation::None);
		}

	private:
		buffer::TridiagonalMemoryBuffer<ProviderT, DomainTypeTraits<T>::Domain> _buffer{};
		Vector<T, ProviderT> _workBuffer{};
	};
}	 // namespace la
