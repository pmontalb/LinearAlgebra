
#pragma once

#include "ISparseSolver.h"

#ifndef LA_USE_CUDA
//	#error "Only Cuda LU sparse solver is supported"
#endif

#include <Kernels/CUDA/BlasWrappers.h>

namespace la
{
	template<typename T, Provider ProviderT>
	class QrSparseSolver final: public ISparseSolver<T, ProviderT>
	{
		static_assert(ProviderT == la::Provider::cuBlas, "Only cuBlas QR sparse solver is supported at the moment");

	public:
		bool Precompute(const SparseMatrix<T, ProviderT>& A) noexcept override
		{
			_buffer = A.GetBuffer();
			return true;
		}

		using ISparseSolver<T, ProviderT>::Solve;
		bool Solve(Matrix<T, ProviderT>& x, const Matrix<T, ProviderT>& b) noexcept override
		{
			return la::routines::cuda::SparseQrSolve(_buffer, b.GetBuffer(), x.GetBuffer());
		}

	private:
		buffer::SparseMemoryTile<ProviderT, DomainTypeTraits<T>::Domain> _buffer{};
	};
}	 // namespace la
