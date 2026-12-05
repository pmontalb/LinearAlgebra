
#ifndef LA_USE_CUDA
	#error "wrong setup"
#endif

#include "SparseMatrixTestTemplate.h"
#include "IgnoreWarning.h"

#include "Sparse/Solvers/QrSparseSolver.h"

using CudaType = std::integral_constant<int, static_cast<int>(la::MemoryDomain::Device)>;

#ifdef __clang__
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wused-but-marked-unused")
#endif

INSTANTIATE_TYPED_TEST_SUITE_P(Cuda, SparseMatrixTests, CudaType, );

#ifdef __clang__
__STOP_IGNORING_WARNINGS__
#endif

class SparseSolverTests: public SparseMatrixTests<CudaType>
{
};

TEST_F(SparseSolverTests, SparseQrSolver)
{
	static constexpr auto MemoryDomain = la::MemoryDomain::Device;
	static constexpr auto N = 10;

	{
		using sm = la::SparseMatrix<float, MemoryDomain>;
		std::vector<typename sm::SparseKeyValueTriple> triples;
		triples.emplace_back(0, 0, -1.0f);
		triples.emplace_back(0, 1, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
		{
			triples.emplace_back(i, i - 1, 1.1f * static_cast<float>(i));
			triples.emplace_back(i, i, 1.0f * static_cast<float>(i));
			triples.emplace_back(i, i + 1, 1.2f * static_cast<float>(i));
		}
		triples.emplace_back(N - 1, N - 2, -3.0f);
		triples.emplace_back(N - 1, N - 1, -4.0f);
		auto m1 = sm(triples, N, N);
		const auto m2 = la::LinSpace<float, MemoryDomain>(1.0f, 2.0f, m1.Rows(), m1.Cols());

		la::QrSparseSolver<float, MemoryDomain> solver;
		solver.Precompute(m1);
		const auto x = solver.Solve(m2);
		const auto m2Golden = m1 * x;
		ASSERT_TRUE(this->AreEqual(m2, m2Golden, 1.59e-5f));
	}

	{
		using sm = la::SparseMatrix<double, MemoryDomain>;
		std::vector<typename sm::SparseKeyValueTriple> triples;
		triples.emplace_back(0, 0, -1.0);
		triples.emplace_back(0, 1, -2.0);
		for (std::size_t i = 1; i < N - 1; ++i)
		{
			triples.emplace_back(i, i - 1, 1.1 * static_cast<double>(i));
			triples.emplace_back(i, i, 1.0 * static_cast<double>(i));
			triples.emplace_back(i, i + 1, 1.2 * static_cast<double>(i));
		}
		triples.emplace_back(N - 1, N - 2, -3.0);
		triples.emplace_back(N - 1, N - 1, -4.0);
		auto m1 = sm(triples, N, N);
		const auto m2 = la::LinSpace<double, MemoryDomain>(1.0, 2.0, m1.Rows(), m1.Cols());

		la::QrSparseSolver<double, MemoryDomain> solver;
		solver.Precompute(m1);
		const auto x = solver.Solve(m2);
		const auto m2Golden = m1 * x;
		ASSERT_TRUE(this->AreEqual(m2, m2Golden, 2.5e-14));
	}
}
