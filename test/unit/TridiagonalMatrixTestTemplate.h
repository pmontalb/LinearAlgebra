
#pragma once

#include <gtest/gtest.h>

#include "Sparse/Matrix/TridiagonalMatrix.h"
#include "Sparse/Solvers/BatchedTridiagonalSolver.h"
#include "Sparse/Solvers/BurnAtBothEndsTridiagonalSolver.h"
#include "Sparse/Solvers/CyclicTridiagonalSolver.h"
#include "Sparse/Solvers/ThomasTridiagonalSolver.h"
#include "Sparse/Tensor/TridiagonalMatrixCollection.h"

template<typename DomainT>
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

	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	{
		using tdm = la::TridiagonalMatrix<float, MemoryDomain>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0f, -1.0f, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
		rows.emplace_back(-3.0f, -4.0f, 0.0f);
		auto m = tdm(rows);
		std::cout << m << std::endl;
	}

	{
		using tdm = la::TridiagonalMatrix<double, MemoryDomain>;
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
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	{
		using tdm = la::TridiagonalMatrix<float, MemoryDomain>;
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
		using tdm = la::TridiagonalMatrix<double, MemoryDomain>;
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
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	{
		using tdm = la::TridiagonalMatrix<float, MemoryDomain>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0f, -1.0f, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
		rows.emplace_back(-3.0f, -4.0f, 0.0f);
		auto m = tdm(rows);
		const auto v = la::LinSpace<float, MemoryDomain>(1.0f, 2.0f, m.Rows());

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
		using tdm = la::TridiagonalMatrix<double, MemoryDomain>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0, -1.0, -2.0);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
		rows.emplace_back(-3.0, -4.0, 0.0);
		auto m = tdm(rows);
		const auto v = la::LinSpace<double, MemoryDomain>(1.0, 2.0, m.Rows());

		auto x1 = m * v;
		auto x2 = m.AsDense() * v;
		auto x3 = m.AsSparse() * v;
		ASSERT_TRUE(this->AreEqual(x1, x2, 7.11e-15));
		ASSERT_TRUE(this->AreEqual(x1, x3, 7.11e-15));

		auto x4 = m.Dot(v, la::MatrixOperation::Transpose);
		auto x5 = m.AsDense().Dot(v, la::MatrixOperation::Transpose);
		auto x6 = m.AsSparse().Dot(v, la::MatrixOperation::Transpose);
		ASSERT_TRUE(this->AreEqual(x4, x5, 7.11e-15));
		ASSERT_TRUE(this->AreEqual(x4, x6, 7.11e-15));
	}
}

TYPED_TEST_P(TridiagonalMatrixTests, Multiply)
{
	static constexpr auto N = 10;
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	{
		using tdm = la::TridiagonalMatrix<float, MemoryDomain>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0f, -1.0f, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
		rows.emplace_back(-3.0f, -4.0f, 0.0f);
		auto m1 = tdm(rows);
		const auto m2 = la::LinSpace<float, MemoryDomain>(1.0f, 2.0f, m1.Rows(), m1.Cols());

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
		using tdm = la::TridiagonalMatrix<double, MemoryDomain>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0, -1.0, -2.0);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
		rows.emplace_back(-3.0, -4.0, 0.0);
		auto m1 = tdm(rows);
		const auto m2 = la::LinSpace<double, MemoryDomain>(1.0, 2.0, m1.Rows(), m1.Cols());

		auto x1 = m1 * m2;
		auto x2 = m1.AsDense() * m2;
		auto x3 = m1.AsSparse() * m2;
		ASSERT_TRUE(this->AreEqual(x1, x2, 1.5e-14));
		ASSERT_TRUE(this->AreEqual(x1, x3, 1.5e-14));

		auto x4 = m1.Multiply(m2, la::MatrixOperation::Transpose);
		auto x5 = m1.AsDense().Multiply(m2, la::MatrixOperation::Transpose);
		auto x6 = m1.AsSparse().Multiply(m2, la::MatrixOperation::Transpose);
		ASSERT_TRUE(this->AreEqual(x4, x5, 1.5e-14));
		ASSERT_TRUE(this->AreEqual(x4, x6, 1.5e-14));
	}
}

TYPED_TEST_P(TridiagonalMatrixTests, ThomasAlgorithm)
{
	static constexpr auto N = 10;
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	{
		using tdm = la::TridiagonalMatrix<float, MemoryDomain>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0f, -1.0f, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
		rows.emplace_back(-3.0f, -4.0f, 0.0f);
		auto m1 = tdm(rows);
		const auto m2 = la::LinSpace<float, MemoryDomain>(1.0f, 2.0f, m1.Rows(), m1.Cols());

		la::ThomasTridiagonalSolver<float, MemoryDomain> solver(m1);
		solver.Factor();
		la::Matrix<float, MemoryDomain> x(m2.Rows(), m2.Cols());
		ASSERT_TRUE(solver.Solve(x, m2));
		auto zero = m1 * x;
		zero -= m2;
		ASSERT_LT(zero.AbsoluteMaximum(), 2.0e-5f);
	}

	{
		using tdm = la::TridiagonalMatrix<double, MemoryDomain>;
		std::vector<typename tdm::Row> rows;
		rows.emplace_back(0.0, -1.0, -2.0);
		for (std::size_t i = 1; i < N - 1; ++i)
			rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
		rows.emplace_back(-3.0, -4.0, 0.0);
		auto m1 = tdm(rows);
		const auto m2 = la::LinSpace<double, MemoryDomain>(1.0, 2.0, m1.Rows(), m1.Cols());

		la::ThomasTridiagonalSolver<double, MemoryDomain> solver(m1);
		solver.Factor();
		la::Matrix<double, MemoryDomain> x(m2.Rows(), m2.Cols());
		ASSERT_TRUE(solver.Solve(x, m2));
		auto zero = m1 * x;
		zero -= m2;
		ASSERT_LT(zero.AbsoluteMaximum(), 5.0e-14);
	}
}

TYPED_TEST_P(TridiagonalMatrixTests, Transpose)
{
	static constexpr auto N = 10;
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	using tdm = la::TridiagonalMatrix<double, MemoryDomain>;
	std::vector<typename tdm::Row> rows;
	rows.emplace_back(0.0, -1.0, -2.0);
	for (std::size_t i = 1; i < N - 1; ++i)
		rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
	rows.emplace_back(-3.0, -4.0, 0.0);
	const auto m = tdm(rows);
	const auto mt = m.Transpose();

	const auto denseT = m.AsDense().Transpose();
	ASSERT_TRUE(this->AreEqual(mt, denseT, 1e-15));
}

TYPED_TEST_P(TridiagonalMatrixTests, BatchedThomasAlgorithm)
{
	static constexpr auto memoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	static constexpr std::size_t nRows = 17;
	static constexpr std::size_t nBatches = 13;

	const auto runCase = []<std::floating_point RealT>(const RealT tol)
	{
		la::StridedTridiagonalMatrices<RealT, memoryDomain> systems(nRows, nBatches);
		la::Matrix<RealT, la::host::defaultHostDomain> xTrueHost(nRows, nBatches);
		la::Matrix<RealT, la::host::defaultHostDomain> rhsHost(nRows, nBatches);

		for (std::size_t k = 0; k < nBatches; ++k)
		{
			la::Vector<RealT, la::host::defaultHostDomain> lowerHost(nRows, RealT { 0 });
			la::Vector<RealT, la::host::defaultHostDomain> diagHost(nRows, RealT { 0 });
			la::Vector<RealT, la::host::defaultHostDomain> upperHost(nRows, RealT { 0 });

			const RealT shift = RealT { 4 } + static_cast<RealT>(k) * static_cast<RealT>(0.25);
			for (std::size_t i = 0; i < nRows; ++i)
			{
				diagHost[i] = shift + static_cast<RealT>(i) * static_cast<RealT>(0.05);
				if (i > 0)
					lowerHost[i] = static_cast<RealT>(-0.8) - static_cast<RealT>(k) * static_cast<RealT>(0.02);
				if (i + 1 < nRows)
					upperHost[i] = static_cast<RealT>(-0.6) - static_cast<RealT>(k) * static_cast<RealT>(0.01);

				xTrueHost(i, k) = std::sin(static_cast<RealT>(i + 1) * static_cast<RealT>(0.3) + static_cast<RealT>(k) * static_cast<RealT>(0.2));
			}

			for (std::size_t i = 0; i < nRows; ++i)
			{
				RealT val = diagHost[i] * xTrueHost(i, k);
				if (i > 0)
					val += lowerHost[i] * xTrueHost(i - 1, k);
				if (i + 1 < nRows)
					val += upperHost[i] * xTrueHost(i + 1, k);
				rhsHost(i, k) = val;
			}

			la::Vector<RealT, memoryDomain> lower(nRows);
			lower.CopyFrom(lowerHost.Get());
			la::Vector<RealT, memoryDomain> diag(nRows);
			diag.CopyFrom(diagHost.Get());
			la::Vector<RealT, memoryDomain> upper(nRows);
			upper.CopyFrom(upperHost.Get());
			const la::TridiagonalMatrix<RealT, memoryDomain> tri(lower, diag, upper);
			systems.SetMatrix(tri, k);
		}

		la::Matrix<RealT, memoryDomain> rhs(nRows, nBatches);
		rhs.CopyFrom(rhsHost.Get());
		la::BatchedTridiagonalSolver<RealT, memoryDomain> solver(systems);
		const auto xSolved = solver.Solve(rhs);
		la::Matrix<RealT, la::host::defaultHostDomain> xSolvedHost(xSolved.Rows(), xSolved.Cols());
		xSolvedHost.CopyFrom(xSolved.Get());

		for (std::size_t k = 0; k < nBatches; ++k)
			for (std::size_t i = 0; i < nRows; ++i)
				EXPECT_NEAR(xSolvedHost(i, k), xTrueHost(i, k), tol);

		la::Matrix<RealT, memoryDomain> xInPlace(rhs);
		ASSERT_TRUE(solver.SolveInPlace(xInPlace.View()));
		la::Matrix<RealT, la::host::defaultHostDomain> xInPlaceHost(xInPlace.Rows(), xInPlace.Cols());
		xInPlaceHost.CopyFrom(xInPlace.Get());
		for (std::size_t k = 0; k < nBatches; ++k)
			for (std::size_t i = 0; i < nRows; ++i)
				EXPECT_NEAR(xInPlaceHost(i, k), xTrueHost(i, k), tol);
	};

	runCase(1e-4f);
	runCase(1e-11);
}

TYPED_TEST_P(TridiagonalMatrixTests, CyclicThomasAlgorithm)
{
	static constexpr auto memoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	static constexpr std::size_t n = 25;
	const auto runCase = []<std::floating_point RealT>(const RealT tol)
	{
		la::Vector<RealT, la::host::defaultHostDomain> lowerHost(n, static_cast<RealT>(-0.35));
		la::Vector<RealT, la::host::defaultHostDomain> diagHost(n, static_cast<RealT>(2.5));
		la::Vector<RealT, la::host::defaultHostDomain> upperHost(n, static_cast<RealT>(-0.45));
		const RealT bottomLeft = static_cast<RealT>(-0.45);
		const RealT topRight = static_cast<RealT>(-0.35);
		lowerHost[0] = RealT { 0 };
		upperHost[n - 1] = RealT { 0 };

		la::Vector<RealT, memoryDomain> lower(n);
		lower.CopyFrom(lowerHost.Get());
		la::Vector<RealT, memoryDomain> diag(n);
		diag.CopyFrom(diagHost.Get());
		la::Vector<RealT, memoryDomain> upper(n);
		upper.CopyFrom(upperHost.Get());
		const la::TridiagonalMatrix<RealT, memoryDomain> tri(lower, diag, upper);
		la::CyclicTridiagonalSolver<RealT, memoryDomain> solver(tri, bottomLeft, topRight);
		ASSERT_TRUE(solver.IsValid());

		la::Vector<RealT, la::host::defaultHostDomain> xTrueHost(n);
		la::Vector<RealT, la::host::defaultHostDomain> bHost(n);
		for (std::size_t i = 0; i < n; ++i)
			xTrueHost[i] = std::cos(static_cast<RealT>(i) * static_cast<RealT>(0.4)) + static_cast<RealT>(0.2) * static_cast<RealT>(i);

		for (std::size_t i = 0; i < n; ++i)
		{
			const std::size_t prev = (i == 0) ? (n - 1) : (i - 1);
			const std::size_t next = (i + 1 == n) ? 0 : (i + 1);
			const RealT lo = (i == 0) ? topRight : lowerHost[i];
			const RealT hi = (i + 1 == n) ? bottomLeft : upperHost[i];
			bHost[i] = lo * xTrueHost[prev] + diagHost[i] * xTrueHost[i] + hi * xTrueHost[next];
		}

		la::Vector<RealT, memoryDomain> b(n);
		b.CopyFrom(bHost.Get());
		la::Vector<RealT, memoryDomain> xSol(n);
		ASSERT_TRUE(solver.Solve(xSol, b));
		la::Vector<RealT, la::host::defaultHostDomain> xSolHost(xSol.Size());
		xSolHost.CopyFrom(xSol.Get());
		for (std::size_t i = 0; i < n; ++i)
			EXPECT_NEAR(xSolHost[i], xTrueHost[i], tol);

		constexpr std::size_t nCols = 6;
		la::Matrix<RealT, la::host::defaultHostDomain> XTrueHost(n, nCols);
		la::Matrix<RealT, la::host::defaultHostDomain> BHost(n, nCols);
		for (std::size_t col = 0; col < nCols; ++col)
		{
			for (std::size_t i = 0; i < n; ++i)
				XTrueHost(i, col) = std::sin(static_cast<RealT>(i + 1) * static_cast<RealT>(0.25) + static_cast<RealT>(col));
			for (std::size_t i = 0; i < n; ++i)
			{
				const std::size_t prev = (i == 0) ? (n - 1) : (i - 1);
				const std::size_t next = (i + 1 == n) ? 0 : (i + 1);
				const RealT lo = (i == 0) ? topRight : lowerHost[i];
				const RealT hi = (i + 1 == n) ? bottomLeft : upperHost[i];
				BHost(i, col) = lo * XTrueHost(prev, col) + diagHost[i] * XTrueHost(i, col) + hi * XTrueHost(next, col);
			}
		}

		la::Matrix<RealT, memoryDomain> B(n, nCols);
		B.CopyFrom(BHost.Get());
		la::Matrix<RealT, memoryDomain> XSol(n, nCols);
		ASSERT_TRUE(solver.Solve(XSol, B));
		la::Matrix<RealT, la::host::defaultHostDomain> XSolHost(XSol.Rows(), XSol.Cols());
		XSolHost.CopyFrom(XSol.Get());
		for (std::size_t col = 0; col < nCols; ++col)
			for (std::size_t i = 0; i < n; ++i)
				EXPECT_NEAR(XSolHost(i, col), XTrueHost(i, col), tol);
	};

	runCase(1e-4f);
	runCase(1e-11);
}

TYPED_TEST_P(TridiagonalMatrixTests, BurnAtBothEndsThomasAlgorithm)
{
	static constexpr auto memoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	if constexpr (la::OnHost<memoryDomain>())
	{
		const auto runCase = []<std::floating_point RealT>(const std::size_t n, const RealT tol)
		{
			la::Vector<RealT, memoryDomain> lower(n, RealT { 0 });
			la::Vector<RealT, memoryDomain> diag(n, RealT { 0 });
			la::Vector<RealT, memoryDomain> upper(n, RealT { 0 });
			la::Vector<RealT, memoryDomain> xTrue(n);
			la::Vector<RealT, memoryDomain> b(n);

			for (std::size_t i = 0; i < n; ++i)
			{
				diag[i] = RealT { 4 } + static_cast<RealT>(i) * static_cast<RealT>(0.1);
				if (i > 0)
					lower[i] = static_cast<RealT>(-0.9);
				if (i + 1 < n)
					upper[i] = static_cast<RealT>(-0.7);
				xTrue[i] = std::sin(static_cast<RealT>(i + 1) * static_cast<RealT>(0.37));
			}

			for (std::size_t i = 0; i < n; ++i)
			{
				RealT val = diag[i] * xTrue[i];
				if (i > 0)
					val += lower[i] * xTrue[i - 1];
				if (i + 1 < n)
					val += upper[i] * xTrue[i + 1];
				b[i] = val;
			}

			const la::TridiagonalMatrix<RealT, memoryDomain> tri(lower, diag, upper);
			la::BurnAtBothEndsTridiagonalSolver<RealT, memoryDomain> solver(tri);
			ASSERT_TRUE(solver.IsValid());

			// Out-of-place solve
			la::Vector<RealT, memoryDomain> xOut(n);
			ASSERT_TRUE(solver.Solve(xOut, b));
			for (std::size_t i = 0; i < n; ++i)
				EXPECT_NEAR(xOut[i], xTrue[i], tol);

			// In-place solve
			la::Vector<RealT, memoryDomain> xInPlace(b);
			ASSERT_TRUE(solver.Solve(xInPlace));
			for (std::size_t i = 0; i < n; ++i)
				EXPECT_NEAR(xInPlace[i], xTrue[i], tol);

			// Fused explicit multiply + BABE solve (T * x = T * xTrue -> x == xTrue)
			if (n >= 3)
			{
				la::Vector<RealT, memoryDomain> xFusedOut(n);
				ASSERT_TRUE(solver.FusedMultiplySolve(xFusedOut, xTrue, tri));
				for (std::size_t i = 0; i < n; ++i)
					EXPECT_NEAR(xFusedOut[i], xTrue[i], tol);

				la::Vector<RealT, memoryDomain> xFusedIn(xTrue);
				ASSERT_TRUE(solver.FusedMultiplySolve(xFusedIn, tri));
				for (std::size_t i = 0; i < n; ++i)
					EXPECT_NEAR(xFusedIn[i], xTrue[i], tol);
			}
		};

		for (const std::size_t n : { std::size_t { 2 }, std::size_t { 3 }, std::size_t { 16 }, std::size_t { 17 }, std::size_t { 64 }, std::size_t { 65 }, std::size_t { 256 }, std::size_t { 257 } })
		{
			runCase(n, 1e-4f);
			runCase(n, 1e-11);
		}
	}
}

// clang-format off
REGISTER_TYPED_TEST_SUITE_P(TridiagonalMatrixTests,
							FromRow,
							Copy,
							Dot,
							Multiply,
							ThomasAlgorithm,
							Transpose,
							BatchedThomasAlgorithm,
							CyclicThomasAlgorithm,
							BurnAtBothEndsThomasAlgorithm
							);
// clang-format on
