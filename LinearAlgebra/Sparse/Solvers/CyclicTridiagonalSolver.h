#pragma once

#include "Dense/Matrix/Matrix.h"
#include "Dense/Vector/Vector.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Device/Kernels/Sparse/Lapack/TridiagonalSolver.h"
#include "Routines/Host/Kernels/Sparse/Lapack/CyclicTridiagonalSolver.h"
#include "Sparse/Matrix/TridiagonalMatrix.h"
#include "Sparse/Solvers/ThomasTridiagonalSolver.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"

#include <concepts>
#include <cstddef>

namespace la
{
	// Solves periodic (cyclic) tridiagonal linear systems A * x = b in O(N) time using the Sherman-Morrison formula:
	//   A = A_tilde + u * v^T,
	// where A_tilde is tridiagonal, topRight = A(0, n - 1), and bottomLeft = A(n - 1, 0).
	// Unified Host (SIMD) and Device (CUDA, zero D2H/H2D) implementation.
	template<std::floating_point RealT = double, MemoryDomain DomainT = defaultMemoryDomain>
	class CyclicTridiagonalSolver final
	{
	public:
		CyclicTridiagonalSolver() noexcept = default;

		CyclicTridiagonalSolver(const TridiagonalMatrix<RealT, DomainT>& matrix, const RealT bottomLeft, const RealT topRight) noexcept
		{
			Factor(matrix, bottomLeft, topRight);
		}

		bool Factor(const TridiagonalMatrix<RealT, DomainT>& matrix, const RealT bottomLeft, const RealT topRight) noexcept
		{
			const auto n = matrix.Rows();
			LA_ASSUME(n >= 2);

			_modified = matrix;
			auto& diag = const_cast<Vector<RealT, DomainT>&>(_modified.GetDiagonal());
			_z = Vector<RealT, DomainT>(n, RealT { 0 });
			_scalars = Vector<RealT, DomainT>(2, RealT { 0 });

			bool setupOk = false;
			if constexpr (OnHost<DomainT>())
				setupOk = host::kernel::CyclicShermanMorrisonSetup(diag.Data(), _z.Data(), _scalars.Data(), n, bottomLeft, topRight);
			else
				setupOk = routines::cuda::CyclicShermanMorrisonSetup(diag.Data(), _z.Data(), _scalars.Data(), n, bottomLeft, topRight);

			if (!setupOk || !_tridiagSolver.Factor(_modified) || !_tridiagSolver.Solve(_z))
				return false;	 // LCOV_EXCL_LINE

			if constexpr (OnHost<DomainT>())
				_isValid = host::kernel::CyclicShermanMorrisonFinalize(_scalars.Data(), _z.Data(), n);
			else
				_isValid = routines::cuda::CyclicShermanMorrisonFinalize(_scalars.Data(), _z.Data(), n);
			return _isValid;
		}

		[[nodiscard]] bool IsValid() const noexcept { return _isValid; }

		[[nodiscard]] bool Solve(IsVector auto&& x) const noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;

			const auto n = _z.Size();
			LA_ASSUME(x.Size() == n);

			if (!_tridiagSolver.Solve(x))
				return false;	 // LCOV_EXCL_LINE

			return Update(x.Data(), n, 1, n);
		}

		[[nodiscard]] bool Solve(IsVector auto&& x, const IsVector auto& b) const noexcept
		{
			x.CopyFrom(b);
			return Solve(x);
		}

		[[nodiscard]] bool Solve(IsMatrix auto&& X) const noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;

			const auto n = _z.Size();
			LA_ASSUME(X.Rows() == n);

			if (!_tridiagSolver.Solve(X))
				return false;	 // LCOV_EXCL_LINE

			return Update(X.Data(), n, X.Cols(), X.LeadingDimension());
		}

		[[nodiscard]] bool Solve(IsMatrix auto&& X, const IsMatrix auto& B) const noexcept
		{
			X.CopyFrom(B);
			return Solve(X);
		}

	private:
		[[nodiscard]] bool Update(RealT* const __restrict data, const std::size_t nRows, const std::size_t nCols, const std::size_t ld) const noexcept
		{
			if constexpr (OnHost<DomainT>())
				return host::kernel::CyclicShermanMorrisonUpdate(data, _z.Data(), _scalars.Data(), nRows, nCols, ld);
			else
				return routines::cuda::CyclicShermanMorrisonUpdate(data, _z.Data(), _scalars.Data(), nRows, nCols, ld);
		}

		TridiagonalMatrix<RealT, DomainT> _modified {};
		ThomasTridiagonalSolver<RealT, DomainT> _tridiagSolver {};
		Vector<RealT, DomainT> _z {};
		Vector<RealT, DomainT> _scalars {};
		bool _isValid = false;
	};
}	 // namespace la
