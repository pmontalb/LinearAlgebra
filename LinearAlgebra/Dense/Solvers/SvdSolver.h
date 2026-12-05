#pragma once

#include "../../Utilities/Concepts.h"
#include "Enums/Provider.h"
#include "Dense/Lapack/Lapack.h"
#include "Dense/Matrix/Matrix.h"
#include "Dense/Vector/Vector.h"

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>

namespace la
{
	template<std::size_t M, std::size_t N, std::floating_point RealT, Provider ProviderT = Provider::OpenBlas>
	class SvdSolver
	{
	public:
		explicit SvdSolver(const IsMatrix auto& matrix)
			: _matrix(matrix.Rows(), matrix.Cols()), _u(matrix.Rows(), matrix.Rows()), _vt(matrix.Cols(), matrix.Cols()), _sigma(std::min(matrix.Rows(), matrix.Cols()))
		{
			_matrix.CopyFrom(matrix);
			Factor();
		}

		void Factor() noexcept { _isValid = svd::Factor(_matrix, _sigma, _u, _vt); }

		[[nodiscard]] bool Solve(IsMatrix auto&& x, const IsMatrix auto& b) noexcept
		{
			x.CopyFrom(b);
			return Solve(x);
		}

		[[nodiscard]] bool Solve(IsMatrix auto&& x) noexcept
		{
			LA_ASSUME(_isValid);
			return svd::Solve(x, _sigma, _u, _vt);
		}

	private:
		ColumnWiseMatrix<RealT, ProviderT, M, N> _matrix;
		ColumnWiseMatrix<RealT, ProviderT, M, M> _u;
		ColumnWiseMatrix<RealT, ProviderT, N, N> _vt;
		Vector<RealT, ProviderT> _sigma;
		bool _isValid = false;
	};

	template<IsMatrix MatrixT>
	SvdSolver(const MatrixT&)
		-> SvdSolver<std::remove_cvref_t<MatrixT>::StaticRows, std::remove_cvref_t<MatrixT>::StaticCols, typename std::remove_cvref_t<MatrixT>::ScalarType,
					 std::remove_cvref_t<MatrixT>::ProviderValue>;
}	 // namespace la
