#pragma once

#include "../../Utilities/Concepts.h"
#include "Dense/Lapack/Lapack.h"
#include "Dense/Vector/Vector.h"
#include "Enums/Provider.h"
#include "Dense/Matrix/Matrix.h"

#include <concepts>
#include <cstddef>

namespace la
{
	template<std::size_t N, std::floating_point RealT, Provider ProviderT = Provider::OpenBlas>
	class PluSolver
	{
	public:
		PluSolver() noexcept = default;

		explicit PluSolver(const IsMatrix auto& matrix) : _p(matrix.Rows()), _lu(matrix.Rows(), matrix.Cols())
		{
			_lu.CopyFrom(matrix);
			Factor();
		}

		bool Factor(const IsMatrix auto& matrix) noexcept
		{
			if constexpr (N == Dynamic)
			{
				if (_lu.Rows() != matrix.Rows() || _lu.Cols() != matrix.Cols())
				{
					_lu = ColumnWiseMatrix<RealT, ProviderT, N, N>(matrix.Rows(), matrix.Cols());
					_p = Vector<int, ProviderT, N>(matrix.Rows());
				}
			}
			_lu.CopyFrom(matrix);
			Factor();
			return _isValid;
		}

		void Factor() noexcept { _isValid = plu::Factor(_lu, _p); }

		[[nodiscard]] bool IsValid() const noexcept { return _isValid; }

		[[nodiscard]] bool Solve(IsMatrix auto&& x, const IsMatrix auto& b) noexcept
		{
			x.CopyFrom(b);
			return Solve(x);
		}

		[[nodiscard]] bool Solve(IsMatrix auto&& x) noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;
			return plu::Solve(x, _lu, _p);
		}

	private:
		Vector<int, ProviderT, N> _p {};
		ColumnWiseMatrix<RealT, ProviderT, N, N> _lu {};
		bool _isValid = false;
	};

	template<IsMatrix MatrixT>
	PluSolver(const MatrixT&)
		-> PluSolver<std::remove_cvref_t<MatrixT>::StaticRows, typename std::remove_cvref_t<MatrixT>::ScalarType, std::remove_cvref_t<MatrixT>::ProviderValue>;
}	 // namespace la
