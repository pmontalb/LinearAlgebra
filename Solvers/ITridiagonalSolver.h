
#pragma once

#include "TridiagonalMatrix.h"
#include "Vector.h"

namespace la
{
	// solve A * x = b where A is tridiagonal
	template<typename T, Provider ProviderT>
	class ITridiagonalSolver
	{
	public:
		virtual ~ITridiagonalSolver() noexcept = default;
		virtual bool Precompute(const TridiagonalMatrix<T, ProviderT>& A) noexcept = 0;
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
		using TridiagonalMemoryBuffer = buffer::TridiagonalMemoryBuffer<ProviderT, DomainT>;
		using Type = typename DomainTraits<DomainT>::Type;

		[[nodiscard]] static bool ThomasAlgorithm(Matrix<T, ProviderT>& out, const TridiagonalMemoryBuffer& A, const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const MatrixOperation opA)
		{
			if constexpr (OnHost<ProviderT>())
				la::routines::host::ThomasAlgorithm(out.GetBuffer(), A, rhs.GetBuffer(), workBuffer.GetBuffer(), opA);
			else
				la::routines::device::ThomasAlgorithm(out.GetBuffer(), A, rhs.GetBuffer(), workBuffer.GetBuffer(), opA);
			return true;
		}

		[[nodiscard]] static bool LuFactorization(TridiagonalMemoryBuffer& luFactorization, Vector<T, ProviderT>& secondUpperDiagonal, Vector<int, ProviderT>& pivot)
		{
			static_assert(ProviderT == la::Provider::Mkl);
			routines::mkl::LuFactorization(luFactorization.GetBuffer(), secondUpperDiagonal.GetBuffer(), pivot.GetBuffer());

			return true;
		}
	};
}
