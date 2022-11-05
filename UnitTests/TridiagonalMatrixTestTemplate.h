
#pragma once

#include <gtest/gtest.h>

#include "TridiagonalMatrix.h"
#include "Solvers/ThomasTridiagonalSolver.h"
#include "Solvers/LuTridiagonalSolver.h"

template<typename ProviderT>
class TridiagonalMatrixTests: public ::testing::Test
{
public:
	template<typename T, typename U, typename V>
	static constexpr bool AreEqual(const T& lhs, const U& rhs, const V tol) noexcept
	{
		if (lhs.Size() != rhs.Size())
			return false;

		const auto _lhs = lhs.Get();
		const auto _rhs = rhs.Get();
		if (_lhs.size() != _rhs.size())
			return false;
		if (_lhs.size() != lhs.Size())
			return false;
		for (std::size_t i = 0; i < lhs.Size(); ++i)
		{
			if (std::abs(_lhs[i] - _rhs[i]) > tol)
			{
				std::cout << "lhs[" << i << "]=" << _lhs[i] << " != rhs[" << i << "]=" << _rhs[i] << " | diff=" << std::abs(_lhs[i] - _rhs[i]) << " > " << tol;
				return false;
			}
		}

		return true;
	}
};

TYPED_TEST_SUITE_P(TridiagonalMatrixTests);

TYPED_TEST_P(TridiagonalMatrixTests, FromRow)
{
	static constexpr auto N = 10;

	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	{
		using tdm = la::TridiagonalMatrix<float, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0f, -1.0f, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
		rows.emplace_back(-3.0f, -4.0f, 0.0f);
		auto m = tdm(rows);
		std::cout << m << std::endl;
	}

	{
		using tdm = la::TridiagonalMatrix<double, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0, -1.0, -2.0);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
		rows.emplace_back(-3.0, -4.0, 0.0);
		auto m = tdm(rows);
		std::cout << m << std::endl;
	}
}

TYPED_TEST_P(TridiagonalMatrixTests, Copy)
{
	static constexpr auto N = 10;
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);

	{
		using tdm = la::TridiagonalMatrix<float, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0f, -1.0f, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
		rows.emplace_back(-3.0f, -4.0f, 0.0f);
		auto m1 = tdm(rows);
		std::cout << m1 << std::endl;

		const tdm m2(m1);
		std::cout << m2 << std::endl;
		ASSERT_TRUE(this->AreEqual(m1, m2, 1e-7f));
	}

	{
		using tdm = la::TridiagonalMatrix<double, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0, -1.0, -2.0);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
		rows.emplace_back(-3.0, -4.0, 0.0);
		auto m1 = tdm(rows);
		std::cout << m1 << std::endl;

		const tdm m2(m1);
		std::cout << m2 << std::endl;
		ASSERT_TRUE(this->AreEqual(m1, m2, 1e-15));
	}
}

TYPED_TEST_P(TridiagonalMatrixTests, Dot)
{
	static constexpr auto N = 10;
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);

	{
		using tdm = la::TridiagonalMatrix<float, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0f, -1.0f, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
		rows.emplace_back(-3.0f, -4.0f, 0.0f);
		auto m = tdm(rows);
		const auto v = la::LinSpace<float, Provider>(1.0f, 2.0f, m.Rows());

		auto x1 = m * v;
		auto x2 = m.AsDense() * v;
		auto x3 = m.AsSparse() * v;
		ASSERT_TRUE(this->AreEqual(x1, x2, 3.82e-6f));
		ASSERT_TRUE(this->AreEqual(x1, x3, 3.82e-6f));

		auto x4 = m.Dot(v, la::MatrixOperation::Transpose);
		auto x5 = m.AsDense().Dot(v, la::MatrixOperation::Transpose);
		auto x6 = m.AsSparse().Dot(v, la::MatrixOperation::Transpose);
		ASSERT_TRUE(this->AreEqual(x4, x5, 3.82e-6f));
		ASSERT_TRUE(this->AreEqual(x4, x6, 3.82e-6f));
	}

	{
		using tdm = la::TridiagonalMatrix<double, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0, -1.0, -2.0);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
		rows.emplace_back(-3.0, -4.0, 0.0);
		auto m = tdm(rows);
		const auto v = la::LinSpace<double, Provider>(1.0, 2.0, m.Rows());

		auto x1 = m * v;
		auto x2 = m.AsDense() * v;
		auto x3 = m.AsSparse() * v;
		ASSERT_TRUE(this->AreEqual(x1, x2, 7.11e-15));
		ASSERT_TRUE(this->AreEqual(x1, x3, 7.11e-15));

		auto x4 = m.Dot(v, la::MatrixOperation::Transpose);
		auto x5 = m.AsDense().Dot(v, la::MatrixOperation::Transpose);
		auto x6 = m.AsSparse().Dot(v, la::MatrixOperation::Transpose);
		ASSERT_TRUE(this->AreEqual(x4, x5, 3.56e-15));
		ASSERT_TRUE(this->AreEqual(x4, x6, 3.56e-15));
	}
}

TYPED_TEST_P(TridiagonalMatrixTests, Multiply)
{
	static constexpr auto N = 10;
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);

	{
		using tdm = la::TridiagonalMatrix<float, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0f, -1.0f, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
		rows.emplace_back(-3.0f, -4.0f, 0.0f);
		auto m1 = tdm(rows);
		const auto m2 = la::LinSpace<float, Provider>(1.0f, 2.0f, m1.Rows(), m1.Cols());

		auto x1 = m1 * m2;
		auto x2 = m1.AsDense() * m2;
		auto x3 = m1.AsSparse() * m2;
		ASSERT_TRUE(this->AreEqual(x1, x2, 3.82e-6f));
		ASSERT_TRUE(this->AreEqual(x1, x3, 3.82e-6f));

		auto x4 = m1.Multiply(m2, la::MatrixOperation::Transpose);
		auto x5 = m1.AsDense().Multiply(m2, la::MatrixOperation::Transpose);
		auto x6 = m1.AsSparse().Multiply(m2, la::MatrixOperation::Transpose);
		ASSERT_TRUE(this->AreEqual(x4, x5, 3.82e-6f));
		ASSERT_TRUE(this->AreEqual(x4, x6, 3.82e-6f));
	}

	{
		using tdm = la::TridiagonalMatrix<double, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0, -1.0, -2.0);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
		rows.emplace_back(-3.0, -4.0, 0.0);
		auto m1 = tdm(rows);
		const auto m2 = la::LinSpace<double, Provider>(1.0, 2.0, m1.Rows(), m1.Cols());

		auto x1 = m1 * m2;
		auto x2 = m1.AsDense() * m2;
		auto x3 = m1.AsSparse() * m2;
		ASSERT_TRUE(this->AreEqual(x1, x2, 7.11e-15));
		ASSERT_TRUE(this->AreEqual(x1, x3, 7.11e-15));

		auto x4 = m1.Multiply(m2, la::MatrixOperation::Transpose);
		auto x5 = m1.AsDense().Multiply(m2, la::MatrixOperation::Transpose);
		auto x6 = m1.AsSparse().Multiply(m2, la::MatrixOperation::Transpose);
		ASSERT_TRUE(this->AreEqual(x4, x5, 7.11e-15));
		ASSERT_TRUE(this->AreEqual(x4, x6, 7.11e-15));
	}
}

TYPED_TEST_P(TridiagonalMatrixTests, ThomasAlgorithm)
{
	static constexpr auto N = 10;
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);

	{
		using tdm = la::TridiagonalMatrix<float, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0f, -1.0f, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
		rows.emplace_back(-3.0f, -4.0f, 0.0f);
		auto m1 = tdm(rows);
		const auto m2 = la::LinSpace<float, Provider>(1.0f, 2.0f, m1.Rows(), m1.Cols());

		la::ThomasTridiagonalSolver<float, Provider> solver;
		solver.Precompute(m1);
		auto x = solver.Solve(m2);
		auto zero = m1 * x;
		zero -= m2;
		ASSERT_LT(zero.AbsoluteMaximum(), 1.61e-5f);
	}

	{
		using tdm = la::TridiagonalMatrix<double, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0, -1.0, -2.0);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
		rows.emplace_back(-3.0, -4.0, 0.0);
		auto m1 = tdm(rows);
		const auto m2 = la::LinSpace<double, Provider>(1.0, 2.0, m1.Rows(), m1.Cols());

		la::ThomasTridiagonalSolver<double, Provider> solver;
		solver.Precompute(m1);
		auto x = solver.Solve(m2);
		auto zero = m1 * x;
		zero -= m2;
		ASSERT_LT(zero.AbsoluteMaximum(), 2.07e-14);
	}
}

TYPED_TEST_P(TridiagonalMatrixTests, LuSolve)
{
	static constexpr auto N = 10;
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);

	{
		using tdm = la::TridiagonalMatrix<float, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0f, -1.0f, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
		rows.emplace_back(-3.0f, -4.0f, 0.0f);
		auto m1 = tdm(rows);
		const auto m2 = la::LinSpace<float, Provider>(1.0f, 2.0f, m1.Rows(), m1.Cols());

		la::LuTridiagonalSolver<float, Provider> solver;
		solver.Precompute(m1);
		auto x = solver.Solve(m2);
		auto zero = m1 * x;
		zero -= m2;
		ASSERT_LT(zero.AbsoluteMaximum(), 6.06e-5f);
	}

	{
		using tdm = la::TridiagonalMatrix<double, Provider>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0, -1.0, -2.0);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
		rows.emplace_back(-3.0, -4.0, 0.0);
		auto m1 = tdm(rows);
		const auto m2 = la::LinSpace<double, Provider>(1.0, 2.0, m1.Rows(), m1.Cols());

		la::LuTridiagonalSolver<double, Provider> solver;
		solver.Precompute(m1);
		auto x = solver.Solve(m2);
		auto zero = m1 * x;
		zero -= m2;
		ASSERT_LT(zero.AbsoluteMaximum(),9.04e-14);
	}
}

// clang-format off
REGISTER_TYPED_TEST_SUITE_P(TridiagonalMatrixTests,
							FromRow,
							Copy,
							Dot,
							Multiply,
							ThomasAlgorithm,
							LuSolve
							);
// clang-format on
