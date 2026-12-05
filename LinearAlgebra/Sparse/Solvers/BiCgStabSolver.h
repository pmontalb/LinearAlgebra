#pragma once

#include "../../Utilities/Concepts.h"
#include "Dense/Vector/Vector.h"
#include "Enums/Provider.h"
#include "Sparse/Lapack/Lapack.h"
#include "Sparse/Matrix/SparseMatrix.h"

#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>

namespace la::sparse
{
	template<std::floating_point RealT, Provider ProviderT = Provider::OpenBlas>
	class BiCgStabSolver
	{
		static_assert(OnHost<ProviderT>(), "BiCgStabSolver requires a host provider");

	public:
		explicit BiCgStabSolver(const std::size_t maxIterations = 0, const RealT tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon())) noexcept
			: _maxIterations(maxIterations), _tolerance(tolerance)
		{
		}

		explicit BiCgStabSolver(const SparseMatrixExpression auto& matrix, const std::size_t maxIterations = 0,
								const RealT tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon())) noexcept
			: _matrix(matrix.View()), _invDiag(matrix.Rows()), _maxIterations(maxIterations), _tolerance(tolerance)
		{
			Factor();
		}

		bool Factor(const SparseMatrixExpression auto& matrix) noexcept
		{
			_matrix = matrix.View();
			_invDiag = Vector<RealT, ProviderT>(matrix.Rows());
			Factor();
			return _isValid;
		}

		void Factor() noexcept { _isValid = !_matrix.Empty() && bicgstab::Factor(_invDiag, _matrix); }

		[[nodiscard]] bool IsValid() const noexcept { return _isValid; }

		[[nodiscard]] bool Solve(IsVector auto&& x, const IsVector auto& b) noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;
			return bicgstab::Solve(x, _matrix, b, _invDiag, _maxIterations, _tolerance).converged;
		}

		[[nodiscard]] bool Solve(IsVector auto&& x) noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;
			Vector<RealT, ProviderT> b(x.Size());
			b.CopyFrom(x);
			x.Fill(RealT { 0 });
			return bicgstab::Solve(x, _matrix, b, _invDiag, _maxIterations, _tolerance).converged;
		}

		[[nodiscard]] bool Solve(IsMatrix auto&& X, const IsMatrix auto& B) noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;
			LA_ASSUME(B.Rows() == _matrix.Rows());
			LA_ASSUME(X.Rows() == _matrix.Cols());
			LA_ASSUME(X.Cols() == B.Cols());
			bool allConverged = true;
			for (std::size_t col = 0; col < B.Cols(); ++col)
			{
				auto xCol = X.Column(col);
				const auto bCol = B.Column(col);
				if (xCol.IsContiguous() && bCol.IsContiguous())
				{
					allConverged = bicgstab::Solve(xCol, _matrix, bCol, _invDiag, _maxIterations, _tolerance).converged && allConverged;
				}
				else
				{
					Vector<RealT, ProviderT> xTmp(xCol);
					const Vector<RealT, ProviderT> bTmp(bCol);
					allConverged = bicgstab::Solve(xTmp, _matrix, bTmp, _invDiag, _maxIterations, _tolerance).converged && allConverged;
					xCol.CopyFrom(xTmp);
				}
			}
			return allConverged;
		}

		[[nodiscard]] bool Solve(IsMatrix auto&& X) noexcept
		{
			if (!_isValid) [[unlikely]]
				return false;
			LA_ASSUME(X.Rows() == _matrix.Rows());
			bool allConverged = true;
			Vector<RealT, ProviderT> bTmp(X.Rows());
			for (std::size_t col = 0; col < X.Cols(); ++col)
			{
				auto xCol = X.Column(col);
				bTmp.CopyFrom(xCol);
				if (xCol.IsContiguous())
				{
					xCol.Fill(RealT { 0 });
					allConverged = bicgstab::Solve(xCol, _matrix, bTmp, _invDiag, _maxIterations, _tolerance).converged && allConverged;
				}
				else
				{
					Vector<RealT, ProviderT> xTmp(X.Rows(), RealT { 0 });
					allConverged = bicgstab::Solve(xTmp, _matrix, bTmp, _invDiag, _maxIterations, _tolerance).converged && allConverged;
					xCol.CopyFrom(xTmp);
				}
			}
			return allConverged;
		}

	private:
		SparseMatrixView<const RealT, ProviderT, SparseFormat::CSR> _matrix {};
		Vector<RealT, ProviderT> _invDiag {};
		std::size_t _maxIterations = 0;
		RealT _tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon());
		bool _isValid = false;
	};

	template<SparseMatrixExpression MatrixT>
	BiCgStabSolver(const MatrixT&) -> BiCgStabSolver<typename std::remove_cvref_t<MatrixT>::ScalarType, std::remove_cvref_t<MatrixT>::ProviderValue>;

	template<SparseMatrixExpression MatrixT>
	BiCgStabSolver(const MatrixT&, std::size_t) -> BiCgStabSolver<typename std::remove_cvref_t<MatrixT>::ScalarType, std::remove_cvref_t<MatrixT>::ProviderValue>;

	template<SparseMatrixExpression MatrixT, std::floating_point TolT>
	BiCgStabSolver(const MatrixT&, std::size_t, TolT) -> BiCgStabSolver<typename std::remove_cvref_t<MatrixT>::ScalarType, std::remove_cvref_t<MatrixT>::ProviderValue>;
}	 // namespace la::sparse
