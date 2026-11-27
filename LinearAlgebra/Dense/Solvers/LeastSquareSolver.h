#pragma once

#include "../../Utilities/Concepts.h"
#include "Dense/Lapack/Lapack.h"
#include "Dense/Vector/Vector.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace la
{
	template<IsMatrix MatrixT, std::floating_point RealT>
	class LeastSquaresSolver
	{
	public:
		explicit LeastSquaresSolver(MatrixT& matrix) noexcept : _matrix(matrix), _scratch((std::min)(matrix.Rows(), matrix.Cols())) {}

		[[nodiscard]] bool Solve(IsMatrix auto& x, const IsMatrix auto& b, const bool accurate = false) noexcept
		{
			x.CopyFrom(b);
			return Solve(x, accurate);
		}

		[[nodiscard]] bool Solve(IsMatrix auto& x, const bool accurate = false) noexcept
		{
			if (_hasRun)
				return false;
			_hasRun = true;
			if (accurate)
				return svd::LeastSquareSolve(x, _matrix, _scratch);
			return qr::LeastSquareSolve(x, _matrix);
		}

	private:
		MatrixT& _matrix;
		Vector<RealT, MatrixT::ProviderValue> _scratch;
		bool _hasRun = false;
	};

	template<IsMatrix T>
	LeastSquaresSolver(T&) -> LeastSquaresSolver<T, typename std::remove_cvref_t<T>::ScalarType>;
}	 // namespace la
