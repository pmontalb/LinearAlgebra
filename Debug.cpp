
#include "Solvers/BatchedTridiagonalSolver.h"
#include "Solvers/LuTridiagonalSolver.h"
#include "Solvers/ThomasTridiagonalSolver.h"
#include "TridiagonalMatrixCollection.h"

int main()
{
	using Real = float;
	static constexpr auto Provider = la::defaultProvider;
	using TM = la::TridiagonalMatrix<Real, Provider>;
	TM m;

	static constexpr std::size_t N = 4;
	static constexpr std::size_t nSolves = 3;
	la::StridedTridiagonalMatrices<Real, Provider> coll(N, nSolves);
	for (std::size_t n = 0; n < nSolves; ++n)
	{
		std::vector<typename TM::Row> rows;
		rows.emplace_back(0.0, -3.0 * static_cast<double>(n + 1), -2.0 * static_cast<double>(n + 1));
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
		rows.emplace_back(-3.0, -4.0, 0.0);
		coll.SetMatrix(TM(rows), n);
	}

	const auto m2 = la::LinSpace<Real, Provider>(1.0, 2.0, coll.Rows(), coll.Matrices());
//	const auto m2 = la::Matrix<Real, Provider>(coll.Rows(), coll.Matrices(), 1.0);
//	std::cout << "rhs=" << std::endl << m2 << std::endl;

	la::BatchedTridiagonalSolver<Real, Provider> solver;
	solver.Precompute(coll);
	auto x = solver.Solve(m2);
	std::cout << "batched sol=" << std::endl << x << std::endl;

	auto xGolden = la::ZerosLike(x);
	for (std::size_t n = 0; n < coll.Matrices(); ++n)
	{
		la::LuTridiagonalSolver<Real, Provider> solverGolden;
		solverGolden.Precompute(coll.GetMatrix(n));

		auto tmp = solverGolden.Solve(m2.Column(n).AsMatrix());
		assert(tmp.Cols() == 1);
		xGolden.Column(n) = tmp.Column(0);
	}
//	std::cout << "sequential solve=" << std::endl << xGolden << std::endl;

}
