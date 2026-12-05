
#pragma once

#include "Routines/Host/Kernels/Dense/Lapack/DampedLeastSquaresSolver.h"

namespace la
{
	template<std::size_t N, std::floating_point RealT = double, Provider ProviderT = Provider::OpenBlas>
	class DampedLeastSquaresSolver
	{
	public:
		explicit DampedLeastSquaresSolver(const std::size_t nRows, const std::size_t nCols = N)
			: _qr(nRows, nCols), _qtb(nRows), _r(nCols, nCols), _s(nCols, nCols), _z(nCols), _x(nCols), _d(nCols), _workspace(nCols), _norms(nCols), _referenceNorms(nCols), _permutation(nCols)
		{
			LA_ASSUME(nCols > 0);
			LA_ASSUME(nRows >= nCols);
		}

		void Resize(const std::size_t nRows, const std::size_t nCols) noexcept
		{
			LA_ASSUME(nCols > 0);
			LA_ASSUME(nRows >= nCols);
			_qr = ColumnWiseMatrix<RealT, ProviderT>(nRows, nCols);
			_qtb = Vector<RealT, ProviderT>(nRows);
			if constexpr (N == std::dynamic_extent)
			{
				_r = RowWiseMatrix<RealT, ProviderT, N, N>(nCols, nCols);
				_s = RowWiseMatrix<RealT, ProviderT, N, N>(nCols, nCols);
				_z = Vector<RealT, ProviderT, N>(nCols);
				_x = Vector<RealT, ProviderT, N>(nCols);
				_d = Vector<RealT, ProviderT, N>(nCols);
				_workspace = Vector<RealT, ProviderT, N>(nCols);
				_norms = Vector<RealT, ProviderT, N>(nCols);
				_referenceNorms = Vector<RealT, ProviderT, N>(nCols);
			}
			_permutation.resize(nCols);
			_hasSolution = false;
		}

		void Factor(const IsMatrix auto& A, const IsVector auto& b) noexcept
		{
			_qr.CopyFrom(A);
			_qtb.CopyFrom(b);
			const auto n = _z.Size();
			host::kernel::PivotedHouseholderQr(_qr.Data(), _qtb.Data(), _permutation.data(), _norms.Data(), _referenceNorms.Data(), _qr.Rows(), n, _qr.LeadingDimension());

			RealT gradientNormSquared = RealT { 0 };
			for (std::size_t j = 0; j < n; ++j)
			{
				RealT gradient = RealT { 0 };
				for (std::size_t i = 0; i <= j; ++i)
				{
					_r(i, j) = _qr(i, j);
					gradient += _r(i, j) * _qtb[i];
				}
				_workspace[j] = gradient;
				gradientNormSquared += gradient * gradient;
			}
			const bool isSquareNormal = la::IsValid(gradientNormSquared) && gradientNormSquared >= (std::numeric_limits<RealT>::min)();
			_gradientNorm = isSquareNormal ? std::sqrt(gradientNormSquared) : host::kernel::EuclideanNorm(_workspace.Data(), n);

			_s.CopyFrom(_r);
			host::kernel::Copy(_z.Data(), _qtb.Data(), n);
			_hasSolution = false;
		}

		void UpdateDamping(const IsVector auto& damping) noexcept
		{
			LA_ASSUME(damping.Size() == _d.Size());
			const auto n = _d.Size();
			for (std::size_t j = 0; j < n; ++j)
			{
				LA_ASSUME(damping[_permutation[j]] >= RealT { 0 });
				_d[j] = std::sqrt(damping[_permutation[j]]);
			}

			_s.CopyFrom(_r);
			host::kernel::Copy(_z.Data(), _qtb.Data(), n);
			host::kernel::FoldDiagonal(_s.Data(), _z.Data(), _workspace.Data(), _d.Data(), n, _s.LeadingDimension());
			_hasSolution = false;
		}

		[[nodiscard]] bool IsFullRank() const noexcept
		{
			auto minDiagonal = _s(0, 0);
			auto maxDiagonal = _s(0, 0);
			for (std::size_t k = 1; k < _z.Size(); ++k)
			{
				minDiagonal = std::min(minDiagonal, _s(k, k));
				maxDiagonal = std::max(maxDiagonal, _s(k, k));
			}
			return minDiagonal > std::numeric_limits<RealT>::epsilon() * static_cast<RealT>(_qr.Rows()) * maxDiagonal;
		}

		void Solve(IsVector auto&& x) noexcept
		{
			LA_ASSUME(x.Size() == _x.Size());
			const auto n = _x.Size();
			host::kernel::Copy(_x.Data(), _z.Data(), n);
			host::kernel::SolveUpperTriangular(_x.Data(), _s.Data(), n, _s.LeadingDimension());
			for (std::size_t j = 0; j < n; ++j)
				x[_permutation[j]] = _x[j];
			_hasSolution = true;
		}

		[[nodiscard]] RealT ComputeSolutionNormSensitivity() noexcept
		{
			LA_ASSUME(_hasSolution);
			const auto n = _x.Size();
			const auto xNorm = host::kernel::EuclideanNorm(_x.Data(), n);
			LA_ASSUME(xNorm > RealT { 0 });

			const auto inverseXNorm = RealT { 1 } / xNorm;
			for (std::size_t j = 0; j < n; ++j)
				_workspace[j] = _x[j] * inverseXNorm;
			host::kernel::SolveUpperTriangularTransposed(_workspace.Data(), _s.Data(), n, _s.LeadingDimension());
			const auto qNorm = host::kernel::EuclideanNorm(_workspace.Data(), n);
			return -(qNorm * xNorm) * qNorm;
		}

		[[nodiscard]] RealT GetGradientNorm() const noexcept { return _gradientNorm; }

	private:
		ColumnWiseMatrix<RealT, ProviderT> _qr;
		Vector<RealT, ProviderT> _qtb;
		RowWiseMatrix<RealT, ProviderT, N, N> _r;
		RowWiseMatrix<RealT, ProviderT, N, N> _s;
		Vector<RealT, ProviderT, N> _z;
		Vector<RealT, ProviderT, N> _x;
		Vector<RealT, ProviderT, N> _d;
		Vector<RealT, ProviderT, N> _workspace;
		Vector<RealT, ProviderT, N> _norms;
		Vector<RealT, ProviderT, N> _referenceNorms;
		std::vector<std::size_t> _permutation;
		RealT _gradientNorm = RealT { 0 };
		bool _hasSolution = false;
	};
}
