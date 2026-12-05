#pragma once

#include "Dense/Vector/Vector.h"
#include "Enums/Provider.h"
#include "Routines/Host/Kernels/Sparse/Lapack/BurnAtBothEndsTridiagonalSolver.h"
#include "Sparse/Matrix/TridiagonalMatrix.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"

#include <concepts>
#include <cstddef>
#include <vector>

namespace la
{
	// Burn-At-Both-Ends (twisted factorization) tridiagonal solver optimized for single right-hand-side solves.
	// Cuts the serial dependency chain in half by running independent top-down and bottom-up sweeps in lockstep.
	template<std::floating_point RealT = double, Provider ProviderT = host::defaultHostProvider>
	class BurnAtBothEndsTridiagonalSolver final
	{
		static_assert(OnHost<ProviderT>(), "BurnAtBothEndsTridiagonalSolver is a host single-RHS solver");

	public:
		BurnAtBothEndsTridiagonalSolver() noexcept = default;

		explicit BurnAtBothEndsTridiagonalSolver(const TridiagonalMatrix<RealT, ProviderT>& matrix) noexcept { Factor(matrix); }

		bool Factor(const TridiagonalMatrix<RealT, ProviderT>& matrix) noexcept
		{
			const auto n = matrix.Rows();
			LA_ASSUME(n >= 1);

			_n = n;
			_mult.resize(n);
			_invDiag.resize(n);
			_backCoeff.resize(n);

			host::kernel::FactorBurnAtBothEnds(_mult.data(), _invDiag.data(), _backCoeff.data(), _multTopMid, _multBotMid, matrix.GetLowerDiagonal().Data(),
											   matrix.GetDiagonal().Data(), matrix.GetUpperDiagonal().Data(), n);
			_isValid = true;
			return true;
		}

		[[nodiscard]] bool IsValid() const noexcept { return _isValid; }

		[[nodiscard]] bool Solve(IsVector auto&& x) const noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;

			LA_ASSUME(x.Size() == _n);
			host::kernel::SolveBurnAtBothEnds(x.Data(), _mult.data(), _invDiag.data(), _backCoeff.data(), _multTopMid, _multBotMid, _n, x.Stride());
			return true;
		}

		[[nodiscard]] bool Solve(IsVector auto&& x, const IsVector auto& b) const noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;

			LA_ASSUME(x.Size() == _n);
			LA_ASSUME(b.Size() == _n);
			host::kernel::SolveBurnAtBothEnds(x.Data(), b.Data(), _mult.data(), _invDiag.data(), _backCoeff.data(), _multTopMid, _multBotMid, _n, x.Stride(), b.Stride());
			return true;
		}

	private:
		std::size_t _n = 0;
		std::vector<RealT> _mult {};
		std::vector<RealT> _invDiag {};
		std::vector<RealT> _backCoeff {};
		RealT _multTopMid = RealT { 0 };
		RealT _multBotMid = RealT { 0 };
		bool _isValid = false;
	};

	template<std::floating_point RealT, Provider ProviderT>
	BurnAtBothEndsTridiagonalSolver(const TridiagonalMatrix<RealT, ProviderT>&) -> BurnAtBothEndsTridiagonalSolver<RealT, ProviderT>;
}	 // namespace la
