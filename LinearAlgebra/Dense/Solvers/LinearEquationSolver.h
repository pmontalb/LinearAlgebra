
#pragma once

#include "../../Utilities/Concepts.h"
#include "Dense/Lapack/Lapack.h"
#include "Dense/Lapack/LapackExtensions.h"
#include "Dense/Matrix/Matrix.h"
#include "Dense/Vector/Vector.h"

#include <cassert>

namespace la
{
	template<IsVector OutVecT, IsMatrix MatrixT, IsVector RhsVecT>
		requires (IsHostObject<OutVecT> && IsHostObject<MatrixT> && IsHostObject<RhsVecT> && std::remove_cvref_t<OutVecT>::IsMutable
				  && (std::remove_cvref_t<MatrixT>::StaticRows == Dynamic || std::remove_cvref_t<MatrixT>::StaticRows > 3)
				  && (std::remove_cvref_t<MatrixT>::StaticCols == Dynamic || std::remove_cvref_t<MatrixT>::StaticCols > 3))
	[[nodiscard]] inline bool Solve(OutVecT& x, const MatrixT& A, const RhsVecT& b) noexcept
	{
		using MatT = std::remove_cvref_t<MatrixT>;
		using RealT = typename MatT::ScalarType;
		constexpr MemoryDomain P = MatT::DomainValue;
		LA_ASSUME(A.Rows() == A.Cols());
		LA_ASSUME(A.Rows() == b.Size());
		LA_ASSUME(x.Size() == b.Size());

		ColumnWiseMatrix<RealT, P, MatT::StaticRows, MatT::StaticCols> lu(A);
		Vector<int, P, MatT::StaticRows> pivots(A.Rows());
		if (!plu::Factor(lu, pivots))
			return false;

		x.CopyFrom(b);
		auto xMat = x.AsMatrix();
		return plu::Solve(xMat, lu, pivots);
	}

	template<IsVector OutVecT, IsMatrix MatrixT, IsVector RhsVecT>
		requires (IsHostObject<OutVecT> && IsHostObject<MatrixT> && IsHostObject<RhsVecT> && std::remove_cvref_t<OutVecT>::IsMutable)
	[[nodiscard]] inline bool SymmetricalSolve(OutVecT& x, const MatrixT& A, const RhsVecT& b) noexcept
	{
		using MatT = std::remove_cvref_t<MatrixT>;
		using RealT = typename MatT::ScalarType;
		constexpr MemoryDomain P = MatT::DomainValue;
		LA_ASSUME(A.Rows() == A.Cols());
		LA_ASSUME(A.Rows() == b.Size());
		LA_ASSUME(x.Size() == b.Size());

		ColumnWiseMatrix<RealT, P, MatT::StaticRows, MatT::StaticCols> cholMat(A);
		if (!chol::Factor(cholMat))
			return false;

		x.CopyFrom(b);
		auto xMat = x.AsMatrix();
		return chol::Solve(xMat, cholMat);
	}
}	 // namespace la
