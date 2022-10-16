
#pragma once

#include "Matrix.h"
#include "Vector.h"

namespace la
{
	// solve A * x = b where A is dense
	template<typename T, Provider ProviderT>
	class IDenseSolver
	{
	public:
		virtual ~IDenseSolver() noexcept = default;
		virtual bool Precompute(const Matrix<T, ProviderT>& matrix) noexcept = 0;
		virtual bool Solve(Matrix<T, ProviderT>& rhs) noexcept = 0;

	protected:
		static constexpr auto DomainT = DomainTypeTraits<T>::Domain;
		using MemoryBuffer = buffer::MemoryBuffer<ProviderT, DomainT>;
		using MemoryTile = buffer::MemoryTile<ProviderT, DomainT>;
		using Type = typename DomainTraits<DomainT>::Type;

		[[nodiscard]] static bool LuFactorization(Matrix<T, ProviderT>& A, Vector<int, ProviderT>& pivot)
		{
			if constexpr (OnHost<ProviderT>())
				return la::routines::host::LuFactorization(A._buffer, pivot._buffer);
			else
			{
				// TODO
			}
		}
		[[nodiscard]] static bool LuSolve(const Matrix<T, ProviderT>& luFactorization, Matrix<T, ProviderT>& rhs, const Vector<int, ProviderT>& pivot, MatrixOperation opA)
		{
			if constexpr (OnHost<ProviderT>())
				return la::routines::host::LuSolve(luFactorization._buffer, rhs._buffer, pivot._buffer, opA);
			else
			{
				// TODO
			}
		}

		[[nodiscard]] static bool QrFactorization(Matrix<T, ProviderT>& A, Vector<T, ProviderT>& tau)
		{
			if constexpr (OnHost<ProviderT>())
				return la::routines::host::QrFactorization(A._buffer, tau._buffer);
			else
			{
				// TODO
			}
		}
		[[nodiscard]] static bool QrSolve(const Matrix<T, ProviderT>& qrFactorization, Matrix<T, ProviderT>& rhs, const Vector<T, ProviderT>& tau, MatrixOperation opA)
		{
			if constexpr (OnHost<ProviderT>())
				return la::routines::host::QrSolve(qrFactorization._buffer, rhs._buffer, tau._buffer, opA);
			else
			{
				// TODO
			}
		}
	};
}
