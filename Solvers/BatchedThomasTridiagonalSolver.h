
#pragma once

#include "ITridiagonalSolver.h"
#include "TridiagonalMatrixCollection.h"

#ifndef LA_USE_CUDA
	#error "Only CUDA Batched Thomas Algorithm is supported at the moment"
#endif

namespace la
{
	template<typename T, Provider ProviderT>
	class BatchedThomasTridiagonalSolver final
	{
	public:
		bool Precompute(const StridedTridiagonalMatrices<T, ProviderT>& A) noexcept
		{
			if (_isInterleaved)
				_workBuffer = Vector<T, ProviderT>();
			_isInterleaved = false;
			_buffer = A.GetBuffer();
			return true;
		}
		bool Precompute(const InterleavedTridiagonalMatrices<T, ProviderT>& A) noexcept
		{
			if (!_isInterleaved)
				_workBuffer = Vector<T, ProviderT>();
			_isInterleaved = true;
			_buffer = A.GetBuffer();
			return true;
		}

		bool SolveInPlace(Matrix<T, ProviderT>& x) noexcept
		{
			if (_isInterleaved)
				la::routines::device::InterleavedThomasAlgorithm(x.GetBuffer(), _buffer, _workBuffer.GetBuffer(), MatrixOperation::None);
			else
				la::routines::device::StridedThomasAlgorithm(x.GetBuffer(), _buffer, _workBuffer.GetBuffer(), MatrixOperation::None);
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
		bool _isInterleaved = false;
	};
}	 // namespace la
