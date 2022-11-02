
#include "Solvers/ThomasTridiagonalSolver.h"

int main()
{
	static constexpr auto Provider = la::Provider::Mkl;
	using TM = la::TridiagonalMatrix<float, Provider>;
	TM m;

	std::vector<typename TM::Row> rows;
	std::size_t N = 10;

	rows.emplace_back(0.0, -1.0, -2.0);
	for (std::size_t i = 1; i < N - 1; ++i)
		rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
	rows.emplace_back(-3.0, -4.0, 0.0);

	m = TM(rows);
	std::cout << m << std::endl;

	auto dm = m.AsDense();
	std::cout << dm << std::endl;

	auto x = m * dm;
	std::cout << x << std::endl;

	auto y = dm * dm;
	std::cout << y << std::endl;

	la::ThomasTridiagonalSolver<float, Provider> solver;
	solver.Precompute(m);
	auto z = solver.Solve(dm);
	std::cout << z << std::endl;
	auto t = m * z;
	t -= dm;
	std::cout << t << std::endl;
}
