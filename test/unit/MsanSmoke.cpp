#include "LinearAlgebra.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace
{
	[[nodiscard]] bool Near(const double a, const double b, const double tol = 1e-10) noexcept
	{
		return std::abs(a - b) <= tol;
	}
}	 // namespace

int main()
{
	// Dense Vector & BLAS Level 1
	la::host::Vector<double> x = la::LinSpace<double, la::host::defaultHostDomain>(1.0, 4.0, 4);
	la::host::Vector<double> y(4, 2.0);
	if (!Near(la::Dot(x, y), 20.0))
		return 1;
	if (!Near(la::EuclideanNorm(x), std::sqrt(30.0)))
		return 2;

	// Static-extent Vector & Matrix
	la::host::Vector<double, 4> sx(4, 1.5);
	la::host::ColumnWiseMatrix<double, 4, 4> sA(4, 4, 0.0);
	for (std::size_t i = 0; i < 4; ++i)
		sA(i, i) = 1.0;
	const auto sy = sA * sx;
	if (!Near(sy[0], 1.5) || !Near(sy[3], 1.5))
		return 3;

	// Dense Matrix, Views, BLAS L2/L3 & Direct Solvers (PLU, QR, Cholesky, SVD)
	la::host::Matrix<double> A(3, 3);
	A(0, 0) = 4.0;
	A(0, 1) = 1.0;
	A(0, 2) = 0.0;
	A(1, 0) = 1.0;
	A(1, 1) = 3.0;
	A(1, 2) = 1.0;
	A(2, 0) = 0.0;
	A(2, 1) = 1.0;
	A(2, 2) = 2.0;

	la::host::Matrix<double> b(3, 1);
	b(0, 0) = 5.0;
	b(1, 0) = 5.0;
	b(2, 0) = 3.0;
	la::host::Matrix<double> sol(3, 1);

	la::PluSolver plu(A);
	if (!plu.Solve(sol, b) || !Near(sol(0, 0), 1.0) || !Near(sol(1, 0), 1.0) || !Near(sol(2, 0), 1.0))
		return 4;

	la::QrSolver qr(A);
	if (!qr.Solve(sol, b) || !Near(sol(0, 0), 1.0) || !Near(sol(1, 0), 1.0) || !Near(sol(2, 0), 1.0))
		return 5;

	la::CholeskySolver chol(A);
	if (!chol.Solve(sol, b) || !Near(sol(0, 0), 1.0) || !Near(sol(1, 0), 1.0) || !Near(sol(2, 0), 1.0))
		return 6;

	la::SvdSolver svd(A);
	if (!svd.Solve(sol, b) || !Near(sol(0, 0), 1.0) || !Near(sol(1, 0), 1.0) || !Near(sol(2, 0), 1.0))
		return 7;

	// Cube & BatchedMultiply
	la::host::Cube<double> cA(3, 3, 2, 1.0);
	la::host::Cube<double> cB(3, 3, 2, 2.0);
	const auto cC = cA.BatchedMultiply(cB);
	if (!Near(cC(0, 0, 0), 6.0) || !Near(cC(2, 2, 1), 6.0))
		return 8;

	// SparseMatrix + CG & BiCGSTAB
	using SpMat = la::host::SparseMatrix<double>;
	const SpMat spA(std::vector<SpMat::SparseKeyValueTriple> { { 0, 0, 4.0 }, { 0, 1, 1.0 }, { 1, 0, 1.0 }, { 1, 1, 3.0 } }, 2, 2);
	const la::host::Vector<double> sb(std::vector<double> { 5.0, 4.0 });
	la::host::Vector<double> sSol(2, 0.0);

	la::sparse::CgSolver cg(spA, 50, 1e-12);
	if (!cg.Solve(sSol, sb) || !Near(sSol[0], 1.0, 1e-9) || !Near(sSol[1], 1.0, 1e-9))
		return 9;

	la::sparse::BiCgStabSolver bicg(spA, 50, 1e-12);
	if (!bicg.Solve(sSol, sb) || !Near(sSol[0], 1.0, 1e-9) || !Near(sSol[1], 1.0, 1e-9))
		return 10;

	// TridiagonalMatrix & TridiagonalSolver
	const la::host::TridiagonalMatrix<double> tdm({ { 0.0, 4.0, -1.0 }, { -1.0, 4.0, -1.0 }, { -1.0, 4.0, 0.0 } });
	la::host::Matrix<double> tRhs(3, 1);
	tRhs(0, 0) = 3.0;
	tRhs(1, 0) = 2.0;
	tRhs(2, 0) = 3.0;
	la::ThomasTridiagonalSolver tSolver(tdm);
	tSolver.Factor();
	if (!tSolver.Solve(tRhs) || !Near(tRhs(0, 0), 1.0) || !Near(tRhs(1, 0), 1.0) || !Near(tRhs(2, 0), 1.0))
		return 11;

	return 0;
}
