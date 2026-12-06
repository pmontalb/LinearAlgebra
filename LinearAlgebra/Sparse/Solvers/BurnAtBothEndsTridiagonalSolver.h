#pragma once

#include "Dense/Vector/Vector.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Host/Kernels/Sparse/Lapack/BurnAtBothEndsTridiagonalSolver.h"
#include "Sparse/Matrix/TridiagonalMatrix.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"

#include <array>
#include <concepts>
#include <cstddef>
#include <vector>

namespace la
{
	// Burn-At-Both-Ends (twisted factorization) tridiagonal solver optimized for single right-hand-side solves.
	// Cuts the serial dependency chain in half by running independent top-down and bottom-up sweeps in lockstep.
	template<std::floating_point RealT = double, MemoryDomain DomainT = host::defaultHostDomain>
	class BurnAtBothEndsTridiagonalSolver final
	{
		static_assert(OnHost<DomainT>(), "BurnAtBothEndsTridiagonalSolver is a host single-RHS solver");

	public:
		BurnAtBothEndsTridiagonalSolver() noexcept = default;

		explicit BurnAtBothEndsTridiagonalSolver(const TridiagonalMatrix<RealT, DomainT>& matrix) noexcept { Factor(matrix); }

		bool Factor(const TridiagonalMatrix<RealT, DomainT>& matrix) noexcept
		{
			const auto n = matrix.Rows();
			LA_ASSUME(n >= 1);

			_n = n;
			_mult.resize(n);
			_invDiag.resize(n);
			_backCoeff.resize(n);

			host::kernel::FactorBurnAtBothEnds(_mult.data(), _invDiag.data(), _backCoeff.data(), _multTopMid, _multBotMid, matrix.GetLowerDiagonal().Data(), matrix.GetDiagonal().Data(),
											   matrix.GetUpperDiagonal().Data(), n);
			if (n >= 256)
			{
				const std::size_t subLen = (n / 4) * 4;
				_subMult.resize(subLen);
				_subInvD.resize(subLen);
				_subUOverD.resize(subLen);
				_subW.resize(subLen);
				_subV.resize(subLen);
				_spikeScratch.resize(subLen);
				host::kernel::FactorSpike4(_subMult.data(), _subInvD.data(), _subUOverD.data(), _subW.data(), _subV.data(), _invS, _tailMult, _tailInvD, _tailLower, matrix.GetLowerDiagonal().Data(),
										   matrix.GetDiagonal().Data(), matrix.GetUpperDiagonal().Data(), n);
			}
			_isValid = true;
			return true;
		}

		[[nodiscard]] bool IsValid() const noexcept { return _isValid; }

		[[nodiscard]] bool Solve(IsVector auto&& x) const noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;

			LA_ASSUME(x.Size() == _n);
			if (_n >= 256 && x.Stride() == 1)
				host::kernel::SolveSpike4(x.Data(), x.Data(), _spikeScratch.data(), _subMult.data(), _subInvD.data(), _subUOverD.data(), _subW.data(), _subV.data(), _invS, _tailMult, _tailInvD,
										  _tailLower, _n);
			else
				host::kernel::SolveBurnAtBothEnds(x.Data(), _mult.data(), _invDiag.data(), _backCoeff.data(), _multTopMid, _multBotMid, _n, x.Stride());
			return true;
		}

		[[nodiscard]] bool Solve(IsVector auto&& x, const IsVector auto& b) const noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;

			LA_ASSUME(x.Size() == _n);
			LA_ASSUME(b.Size() == _n);
			if (_n >= 256 && x.Stride() == 1 && b.Stride() == 1)
				host::kernel::SolveSpike4(x.Data(), b.Data(), _spikeScratch.data(), _subMult.data(), _subInvD.data(), _subUOverD.data(), _subW.data(), _subV.data(), _invS, _tailMult, _tailInvD,
										  _tailLower, _n);
			else
				host::kernel::SolveBurnAtBothEnds(x.Data(), b.Data(), _mult.data(), _invDiag.data(), _backCoeff.data(), _multTopMid, _multBotMid, _n, x.Stride(), b.Stride());
			return true;
		}

		[[nodiscard]] bool FusedMultiplySolve(IsVector auto&& x, const IsVector auto& b, const TridiagonalMatrix<RealT, DomainT>& A) const noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;

			LA_ASSUME(x.Size() == _n);
			LA_ASSUME(b.Size() == _n);
			LA_ASSUME(A.Rows() == _n);
			LA_ASSUME(_n >= 3);
			host::kernel::FusedMultiplySolveBurnAtBothEnds(x.Data(), b.Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), _mult.data(), _invDiag.data(),
														   _backCoeff.data(), _multTopMid, _multBotMid, _n, x.Stride(), b.Stride());
			return true;
		}

		[[nodiscard]] bool FusedMultiplySolve(IsVector auto&& x, const TridiagonalMatrix<RealT, DomainT>& A) const noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;

			LA_ASSUME(x.Size() == _n);
			LA_ASSUME(A.Rows() == _n);
			LA_ASSUME(_n >= 3);
			host::kernel::FusedMultiplySolveBurnAtBothEnds(x.Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), _mult.data(), _invDiag.data(), _backCoeff.data(),
														   _multTopMid, _multBotMid, _n, x.Stride());
			return true;
		}

	private:
		std::size_t _n = 0;
		std::vector<RealT> _mult {};
		std::vector<RealT> _invDiag {};
		std::vector<RealT> _backCoeff {};
		RealT _multTopMid = RealT { 0 };
		RealT _multBotMid = RealT { 0 };
		std::vector<RealT> _subMult {};
		std::vector<RealT> _subInvD {};
		std::vector<RealT> _subUOverD {};
		std::vector<RealT> _subW {};
		std::vector<RealT> _subV {};
		mutable std::vector<RealT> _spikeScratch {};
		std::array<RealT, 36> _invS {};
		std::array<RealT, 3> _tailMult {};
		std::array<RealT, 3> _tailInvD {};
		std::array<RealT, 3> _tailLower {};
		bool _isValid = false;
	};

	template<std::floating_point RealT, MemoryDomain DomainT>
	BurnAtBothEndsTridiagonalSolver(const TridiagonalMatrix<RealT, DomainT>&) -> BurnAtBothEndsTridiagonalSolver<RealT, DomainT>;
}	 // namespace la
