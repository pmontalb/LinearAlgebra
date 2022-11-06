
#pragma once

#include "ITridiagonalSolver.h"
#include "TridiagonalMatrixCollection.h"

#ifndef LA_USE_CUDA
	#error "Only CUDA Batched Thomas Algorithm is supported at the moment"
#endif

namespace la
{
	template<typename T, Provider ProviderT>
	class BatchedTridiagonalSolver final
	{
	public:
		bool Precompute(const StridedTridiagonalMatrices<T, ProviderT>& A) noexcept
		{
			_workBuffer = {};
			_buffer = A.GetBuffer();
			return true;
		}

		bool SolveInPlace(Matrix<T, ProviderT>& x) noexcept
		{
			la::routines::device::BatchedTridiagonalSolver(x.GetBuffer(), _buffer, _workBuffer.GetBuffer(), MatrixOperation::None);
			return true;
		}
		bool Solve(Matrix<T, ProviderT>& x, const Matrix<T, ProviderT>& b) noexcept
		{
			x = b;
			return SolveInPlace(x);
		}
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

	private:
		buffer::TridiagonalMemoryTile<ProviderT, DomainTypeTraits<T>::Domain> _buffer{};
		Vector<T, ProviderT> _workBuffer{};
	};
}	 // namespace la
