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
	class QrSolver
	{
		static constexpr MathDomain Domain = DomainTypeTraits<RealT>::Domain;

	public:
		QrSolver() noexcept = default;
		QrSolver(const QrSolver&) = delete;
		QrSolver& operator=(const QrSolver&) = delete;

		~QrSolver() noexcept
		{
			if constexpr (OnDevice<ProviderT>())
			{
				if (_workPtr != 0x0)
				{
					// NOLINTNEXTLINE
					auto* ptr = reinterpret_cast<RealT*>(_workPtr);
					la::routines::Free<ProviderT>(ptr);
					_workPtr = 0x0;
				}
			}
		}

		explicit QrSolver(const IsMatrix auto& matrix) : _matrix(matrix.Rows(), matrix.Cols()), _tau(matrix.Rows())
		{
			_matrix.CopyFrom(matrix);
			Factor();
		}

		bool Factor(const IsMatrix auto& matrix) noexcept
		{
			if constexpr (N == Dynamic)
			{
				if (_matrix.Rows() != matrix.Rows() || _matrix.Cols() != matrix.Cols())
				{
					_matrix = ColumnWiseMatrix<RealT, ProviderT, N, N>(matrix.Rows(), matrix.Cols());
					_tau = Vector<RealT, ProviderT, N>(matrix.Rows());
				}
			}
			_matrix.CopyFrom(matrix);
			Factor();
			return _isValid;
		}

		void Factor() noexcept
		{
			if constexpr (OnHost<ProviderT>())
				_isValid = qr::Factor(_matrix, _tau);
			else
				_isValid = qr::Factor(_matrix, _tau, _workPtr, _workSize);
		}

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
			if constexpr (OnHost<ProviderT>())
				return qr::Solve(x, _matrix, _tau);
			else
				return qr::Solve(x, _matrix, _tau, _workPtr, _workSize);
		}

	private:
		ColumnWiseMatrix<RealT, ProviderT, N, N> _matrix {};
		Vector<RealT, ProviderT, N> _tau {};
		std::uintptr_t _workPtr = 0x0;
		std::size_t _workSize = 0;
		bool _isValid = false;
	};

	template<IsMatrix MatrixT>
	QrSolver(const MatrixT&)
		-> QrSolver<std::remove_cvref_t<MatrixT>::StaticRows, typename std::remove_cvref_t<MatrixT>::ScalarType, std::remove_cvref_t<MatrixT>::ProviderValue>;
}	 // namespace la
