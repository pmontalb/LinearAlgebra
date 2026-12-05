
#ifndef LA_USE_MKL
	#error "wrong setup"
#endif

#include "IgnoreWarning.h"
#include "SparseMatrixTestTemplate.h"

#include "Sparse/Solvers/PardisoLuSparseSolver.h"

using MklType = std::integral_constant<int, static_cast<int>(la::MemoryDomain::Host)>;

#ifdef __clang__
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wused-but-marked-unused")
#endif

INSTANTIATE_TYPED_TEST_SUITE_P(Mkl, SparseMatrixTests, MklType, );

#ifdef __clang__
__STOP_IGNORING_WARNINGS__
#endif

class PardisoSolverTests: public SparseMatrixTests<MklType>
{
};

TEST_F(PardisoSolverTests, SparseLuSolver)
{
	static constexpr auto MemoryDomain = la::MemoryDomain::Host;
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

		la::PardisoLuSparseSolver<float, MemoryDomain> solver;
		solver.Precompute(m1);
		const auto x = solver.Solve(m2);
		const auto m2Golden = m1 * x;
		ASSERT_TRUE(this->AreEqual(m2, m2Golden, 1.14e-5f));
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

		la::PardisoLuSparseSolver<double, MemoryDomain> solver;
		solver.Precompute(m1);
		const auto x = solver.Solve(m2);
		const auto m2Golden = m1 * x;
		ASSERT_TRUE(this->AreEqual(m2, m2Golden, 2.5e-14));
	}
}

TEST_F(PardisoSolverTests, SparseLuSolverTestCase)
{
	std::filesystem::path path = testing::UnitTest::GetInstance()->current_test_info()->file();
	const auto filePath = path.parent_path().string() + "/Data/";

	static constexpr auto MemoryDomain = la::MemoryDomain::Host;
	la::Matrix<float, MemoryDomain> A;
	A.FromBinaryFile(filePath + "InvertibleMatrixFloat.npy");

	const auto _A = A.Get();
	std::vector<typename la::SparseMatrix<float, MemoryDomain>::SparseKeyValueTriple> triples;
	for (std::size_t i = 0; i < A.Rows(); ++i)
	{
		for (std::size_t j = 0; j < A.Cols(); ++j)
		{
			if (std::abs(_A[i + j * A.Rows()]) > 1e-7f)
				triples.emplace_back(i, j, _A[i + j * A.Rows()]);
		}
	}

	la::SparseMatrix<float, MemoryDomain> spA(triples, A.Rows(), A.Cols());
	ASSERT_FLOAT_EQ((spA.AsDense() - A).AbsoluteMaximum(), 0.0f);

	la::PardisoLuSparseSolver<float, MemoryDomain> sparseSolver;
	ASSERT_TRUE(sparseSolver.Precompute(spA));

	la::Vector<float, MemoryDomain> b;
	b.FromBinaryFile(filePath + "OnesFloat.npy");

	const auto sol = sparseSolver.Solve(b.AsMatrix());

	for (const auto& x : sol.Get())
		EXPECT_NEAR(x, 1.0, 9e-6);
}

TEST_F(PardisoSolverTests, SparseLuSolverTestCaseBigger)
{
	std::filesystem::path path = testing::UnitTest::GetInstance()->current_test_info()->file();
	const auto filePath = path.parent_path().string() + "/Data/";

	static constexpr auto MemoryDomain = la::MemoryDomain::Host;
	la::Matrix<float, MemoryDomain> A;
	A.FromBinaryFile(filePath + "InvertibleMatrixFloatBigger.npy");

	const auto _A = A.Get();
	std::vector<typename la::SparseMatrix<float, MemoryDomain>::SparseKeyValueTriple> triples;
	for (std::size_t i = 0; i < A.Rows(); ++i)
	{
		for (std::size_t j = 0; j < A.Cols(); ++j)
		{
			if (std::abs(_A[i + j * A.Rows()]) > 1e-7f)
				triples.emplace_back(i, j, _A[i + j * A.Rows()]);
		}
	}

	la::SparseMatrix<float, MemoryDomain> spA(triples, A.Rows(), A.Cols());
	ASSERT_FLOAT_EQ((spA.AsDense() - A).AbsoluteMaximum(), 0.0f);

	la::PardisoLuSparseSolver<float, MemoryDomain> sparseSolver;
	ASSERT_TRUE(sparseSolver.Precompute(spA));

	la::Vector<float, MemoryDomain> b;
	b.FromBinaryFile(filePath + "OnesFloatBigger.npy");

	const auto sol = sparseSolver.Solve(b.AsMatrix());

	for (const auto& x : sol.Get())
		EXPECT_NEAR(x, 1.0, 1.7e-6);
}

TEST_F(PardisoSolverTests, PrecomputeTwiceRebuildsContext)
{
	static constexpr auto MemoryDomain = la::MemoryDomain::Host;
	using Sm = la::SparseMatrix<double, MemoryDomain>;
	Sm m1({ { 0, 0, 4.0 }, { 0, 1, 1.0 }, { 1, 0, 1.0 }, { 1, 1, 3.0 } }, 2, 2);
	la::Matrix<double, MemoryDomain> b(2, 1);
	b(0, 0) = 5.0;
	b(1, 0) = 4.0;

	la::PardisoLuSparseSolver<double, MemoryDomain> solver;
	ASSERT_TRUE(solver.Precompute(m1));
	ASSERT_TRUE(solver.Precompute(m1));
	const auto x = solver.Solve(b.View());
	EXPECT_NEAR(x(0, 0), 1.0, 1e-12);
	EXPECT_NEAR(x(1, 0), 1.0, 1e-12);
}

TEST_F(PardisoSolverTests, SolveOnMovedFromSolverReturnsFalse)
{
	static constexpr auto MemoryDomain = la::MemoryDomain::Host;
	la::PardisoLuSparseSolver<double, MemoryDomain> solver1;
	la::PardisoLuSparseSolver<double, MemoryDomain> solver2(std::move(solver1));
	la::PardisoLuSparseSolver<double, MemoryDomain> solver3;
	solver3 = std::move(solver2);

	la::Matrix<double, MemoryDomain> b(2, 1, 1.0);
	la::Matrix<double, MemoryDomain> x(2, 1, 0.0);
	EXPECT_FALSE(solver1.Solve(x, b.View()));
	EXPECT_FALSE(solver2.Solve(x, b.View()));
}
