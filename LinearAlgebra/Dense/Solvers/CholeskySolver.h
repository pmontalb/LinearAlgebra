#pragma once

#include "../../Utilities/Concepts.h"
#include "Enums/MemoryDomain.h"
#include "Dense/Lapack/Lapack.h"
#include "Dense/Matrix/Matrix.h"

#include <concepts>
#include <cstddef>

namespace la
{
	template<std::size_t N, std::floating_point RealT, MemoryDomain DomainT = MemoryDomain::Host>
	class CholeskySolver
	{
	public:
		explicit CholeskySolver(const IsMatrix auto& matrix) : _l(matrix.Rows(), matrix.Cols())
		{
			_l.CopyFrom(matrix);
			Factor();
		}

		void Factor() noexcept { _isValid = chol::Factor(_l); }

		[[nodiscard]] bool Solve(IsMatrix auto&& x, const IsMatrix auto& b) noexcept
		{
			x.CopyFrom(b);
			return Solve(x);
		}

		[[nodiscard]] bool Solve(IsMatrix auto&& x) noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;
			return chol::Solve(x, _l);
		}

	private:
		ColumnWiseMatrix<RealT, DomainT, N, N> _l;
		bool _isValid = false;
	};

	template<IsMatrix MatrixT>
	CholeskySolver(const MatrixT&)
		-> CholeskySolver<std::remove_cvref_t<MatrixT>::StaticRows, typename std::remove_cvref_t<MatrixT>::ScalarType, std::remove_cvref_t<MatrixT>::DomainValue>;
}	 // namespace la
