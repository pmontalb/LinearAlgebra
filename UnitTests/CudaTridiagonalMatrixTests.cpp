
#ifndef LA_USE_CUDA
	#error "wrong setup"
#endif

#include "TridiagonalMatrixTestTemplate.h"
#include "IgnoreWarning.h"

#include "Solvers/BatchedTridiagonalSolver.h"
#include "TridiagonalMatrixCollection.h"

using CudaType = std::integral_constant<int, static_cast<int>(la::Provider::cuBlas)>;

#ifdef __clang__
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wused-but-marked-unused")
#endif

INSTANTIATE_TYPED_TEST_SUITE_P(Cuda, TridiagonalMatrixTests, CudaType, );

#ifdef __clang__
__STOP_IGNORING_WARNINGS__
#endif

class TridiagonalSolverTests: public TridiagonalMatrixTests<CudaType>
{
};

TEST_F(TridiagonalSolverTests, Strided)
{
	static constexpr auto Provider = la::Provider::cuBlas;
	static constexpr auto N = 10;
	static constexpr std::size_t nSolves = 5;

	{
		using Real = float;
		using TM = la::TridiagonalMatrix<Real, Provider>;
		la::StridedTridiagonalMatrices<Real, Provider> matrices(N, nSolves);
		for (std::size_t n = 0; n < nSolves; ++n)
		{
			std::vector<typename TM::Row> rows;
			rows.emplace_back(0.0, -3.0 * static_cast<double>(n + 1), -2.0 * static_cast<double>(n + 1));
			for (std::size_t i = 1; i < N - 1; ++i)
				rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
			rows.emplace_back(-3.0, -4.0, 0.0);
			matrices.SetMatrix(TM(rows), n);
		}

		const auto m2 = la::LinSpace<Real, Provider>(1.0, 2.0, matrices.Rows(), matrices.Matrices());

		la::BatchedTridiagonalSolver<Real, Provider> solver;
		solver.Precompute(matrices);
		auto x = solver.Solve(m2);
		auto xGolden = la::ZerosLike(x);
		for (std::size_t n = 0; n < matrices.Matrices(); ++n)
		{
			la::LuTridiagonalSolver<Real, Provider> solverGolden;
			solverGolden.Precompute(matrices.GetMatrix(n));

			auto tmp = solverGolden.Solve(m2.Column(n).AsMatrix());
			assert(tmp.Cols() == 1);
			xGolden.Column(n) = tmp.Column(0);
		}

		auto error = x - xGolden;
		ASSERT_LT(error.AbsoluteMaximum(), 1e-8f);
	}

	{
		using Real = double;
		using TM = la::TridiagonalMatrix<Real, Provider>;
		la::StridedTridiagonalMatrices<Real, Provider> matrices(N, nSolves);
		for (std::size_t n = 0; n < nSolves; ++n)
		{
			std::vector<typename TM::Row> rows;
			rows.emplace_back(0.0, -3.0 * static_cast<double>(n + 1), -2.0 * static_cast<double>(n + 1));
			for (std::size_t i = 1; i < N - 1; ++i)
				rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
			rows.emplace_back(-3.0, -4.0, 0.0);
			matrices.SetMatrix(TM(rows), n);
		}

		const auto m2 = la::LinSpace<Real, Provider>(1.0, 2.0, matrices.Rows(), matrices.Matrices());

		la::BatchedTridiagonalSolver<Real, Provider> solver;
		solver.Precompute(matrices);
		auto x = solver.Solve(m2);
		auto xGolden = la::ZerosLike(x);
		for (std::size_t n = 0; n < matrices.Matrices(); ++n)
		{
			la::LuTridiagonalSolver<Real, Provider> solverGolden;
			solverGolden.Precompute(matrices.GetMatrix(n));

			auto tmp = solverGolden.Solve(m2.Column(n).AsMatrix());
			assert(tmp.Cols() == 1);
			xGolden.Column(n) = tmp.Column(0);
		}

		auto error = x - xGolden;
		ASSERT_LT(error.AbsoluteMaximum(), 1e-16);
	}
}

