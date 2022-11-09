
#pragma once

#include "Matrix.h"
#include "Vector.h"

#include "Kernels/Routines/Blas.h"

namespace la
{
	// solve A * x = b where A is dense
	template<typename T, Provider ProviderT>
	class IDenseSolver
	{
	public:
		virtual ~IDenseSolver() noexcept
		{
			// means the solver impl already took care of that
			if (_workBuffer.pointer == 0x0)
				return;

			if constexpr (OnHost<ProviderT>())
				la::routines::host::Free(_workBuffer);
			else
				la::routines::device::Free(_workBuffer);
		}
		virtual bool Precompute(const Matrix<T, ProviderT>& matrix) noexcept = 0;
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

	protected:
		static constexpr auto DomainT = DomainTypeTraits<T>::Domain;
		using MemoryBuffer = buffer::MemoryBuffer<ProviderT, DomainT>;
		using MemoryTile = buffer::MemoryTile<ProviderT, DomainT>;
		using Type = typename DomainTraits<DomainT>::Type;

		[[nodiscard]] static bool LuFactorization(Matrix<T, ProviderT>& A, Vector<int, ProviderT>& pivot)
		{
			if constexpr (OnHost<ProviderT>())
				return la::routines::host::LuFactorization(A.GetBuffer(), pivot.GetBuffer());
			else
				return la::routines::device::LuFactorization(A.GetBuffer(), pivot.GetBuffer());
		}
		[[nodiscard]] static bool LuSolve(const Matrix<T, ProviderT>& luFactorization, Matrix<T, ProviderT>& rhs, const Vector<int, ProviderT>& pivot, MatrixOperation opA)
		{
			if constexpr (OnHost<ProviderT>())
				return la::routines::host::LuSolve(luFactorization.GetBuffer(), rhs.GetBuffer(), pivot.GetBuffer(), opA);
			else
				return la::routines::device::LuSolve(luFactorization.GetBuffer(), rhs.GetBuffer(), pivot.GetBuffer(), opA);
		}

		[[nodiscard]] bool QrFactorization(Matrix<T, ProviderT>& A, Vector<T, ProviderT>& tau)
		{
			if constexpr (OnHost<ProviderT>())
				return la::routines::host::QrFactorization(A.GetBuffer(), tau.GetBuffer(), _workBuffer);
			else
				return la::routines::device::QrFactorization(A.GetBuffer(), tau.GetBuffer(), _workBuffer);
		}
		[[nodiscard]] bool QrSolve(const Matrix<T, ProviderT>& qrFactorization, Matrix<T, ProviderT>& rhs, const Vector<T, ProviderT>& tau, MatrixOperation opA)
		{
			if constexpr (OnHost<ProviderT>())
				return la::routines::host::QrSolve(qrFactorization.GetBuffer(), rhs.GetBuffer(), tau.GetBuffer(), _workBuffer, opA);
			else
				return la::routines::device::QrSolve(qrFactorization.GetBuffer(), rhs.GetBuffer(), tau.GetBuffer(), _workBuffer, opA);
		}

	private:
		buffer::MemoryBuffer<ProviderT, DomainT> _workBuffer { 0x0, 0 };
	};
}
