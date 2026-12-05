
#pragma once

#include <gtest/gtest.h>

#include "Sparse/Tensor/SparseTensor.h"

template<typename DomainT>
class SparseCubeTests: public ::testing::Test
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

TYPED_TEST_SUITE_P(SparseCubeTests);

TYPED_TEST_P(SparseCubeTests, FromKeyValueTriple)
{
	static constexpr auto N = 10;
	static constexpr auto M = 3;

	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	{
		using Real = float;
		using sm = la::SparseMatrix<Real, MemoryDomain>;
		std::vector<std::vector<typename sm::SparseKeyValueTriple>> triples(M);
		for (std::size_t m = 0; m < M; ++m)
		{
			triples[m].emplace_back(0, 0, -1.0f);
			triples[m].emplace_back(0, 1, -2.0f);
			for (std::size_t i = 1; i < N - 1; ++i)
			{
				triples[m].emplace_back(i, i - 1, Real(1.1) * static_cast<Real>(i));
				triples[m].emplace_back(i, i, Real(1.0) * static_cast<Real>(i));
				triples[m].emplace_back(i, i + 1, Real(1.2) * static_cast<Real>(i));
			}
			triples[m].emplace_back(N - 1, N - 2, Real(-3.0));
			triples[m].emplace_back(N - 1, N - 1, Real(-4.0));
		}
		auto sc = la::SparseCube<Real, MemoryDomain>(triples, N, N);
		std::cout << sc << std::endl;
	}

	{
		using Real = double;
		using sm = la::SparseMatrix<Real, MemoryDomain>;
		std::vector<std::vector<typename sm::SparseKeyValueTriple>> triples(M);
		for (std::size_t m = 0; m < M; ++m)
		{
			triples[m].emplace_back(0, 0, -1.0f);
			triples[m].emplace_back(0, 1, -2.0f);
			for (std::size_t i = 1; i < N - 1; ++i)
			{
				triples[m].emplace_back(i, i - 1, Real(1.1) * static_cast<Real>(i));
				triples[m].emplace_back(i, i, Real(1.0) * static_cast<Real>(i));
				triples[m].emplace_back(i, i + 1, Real(1.2) * static_cast<Real>(i));
			}
			triples[m].emplace_back(N - 1, N - 2, Real(-3.0));
			triples[m].emplace_back(N - 1, N - 1, Real(-4.0));
		}
		auto sc = la::SparseCube<Real, MemoryDomain>(triples, N, N);
		std::cout << sc << std::endl;
	}
}

TYPED_TEST_P(SparseCubeTests, Copy)
{
	static constexpr auto N = 10;
	static constexpr auto M = 3;
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	{
		using Real = float;
		using sm = la::SparseMatrix<Real, MemoryDomain>;
		std::vector<std::vector<typename sm::SparseKeyValueTriple>> triples(M);
		for (std::size_t m = 0; m < M; ++m)
		{
			triples[m].emplace_back(0, 0, -1.0f);
			triples[m].emplace_back(0, 1, -2.0f);
			for (std::size_t i = 1; i < N - 1; ++i)
			{
				triples[m].emplace_back(i, i - 1, Real(1.1) * static_cast<Real>(i));
				triples[m].emplace_back(i, i, Real(1.0) * static_cast<Real>(i));
				triples[m].emplace_back(i, i + 1, Real(1.2) * static_cast<Real>(i));
			}
			triples[m].emplace_back(N - 1, N - 2, Real(-3.0));
			triples[m].emplace_back(N - 1, N - 1, Real(-4.0));
		}
		auto sc = la::SparseCube<Real, MemoryDomain>(triples, N, N);

		const auto sc2(sc);
		std::cout << sc2 << std::endl;
		ASSERT_EQ(sc2.Matrices(), sc.Matrices());
		for (std::size_t k = 0; k < sc.Matrices(); ++k)
			ASSERT_TRUE(this->AreEqual(sc.GetMatrix(k), sc2.GetMatrix(k), 1e-7f));
	}

	{
		using Real = double;
		using sm = la::SparseMatrix<Real, MemoryDomain>;
		std::vector<std::vector<typename sm::SparseKeyValueTriple>> triples(M);
		for (std::size_t m = 0; m < M; ++m)
		{
			triples[m].emplace_back(0, 0, -1.0f);
			triples[m].emplace_back(0, 1, -2.0f);
			for (std::size_t i = 1; i < N - 1; ++i)
			{
				triples[m].emplace_back(i, i - 1, Real(1.1) * static_cast<Real>(i));
				triples[m].emplace_back(i, i, Real(1.0) * static_cast<Real>(i));
				triples[m].emplace_back(i, i + 1, Real(1.2) * static_cast<Real>(i));
			}
			triples[m].emplace_back(N - 1, N - 2, Real(-3.0));
			triples[m].emplace_back(N - 1, N - 1, Real(-4.0));
		}
		auto sc = la::SparseCube<Real, MemoryDomain>(triples, N, N);

		const auto sc2(sc);
		std::cout << sc2 << std::endl;
		ASSERT_EQ(sc2.Matrices(), sc.Matrices());
		for (std::size_t k = 0; k < sc.Matrices(); ++k)
			ASSERT_TRUE(this->AreEqual(sc.GetMatrix(k), sc2.GetMatrix(k), 1e-15));
	}
}

TYPED_TEST_P(SparseCubeTests, Dot)
{
	static constexpr auto N = 10;
	static constexpr auto M = 3;
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	{
		using Real = float;
		using sm = la::SparseMatrix<Real, MemoryDomain>;
		std::vector<std::vector<typename sm::SparseKeyValueTriple>> triples(M);
		for (std::size_t m = 0; m < M; ++m)
		{
			triples[m].emplace_back(0, 0, -1.0f);
			triples[m].emplace_back(0, 1, -2.0f);
			for (std::size_t i = 1; i < N - 1; ++i)
			{
				triples[m].emplace_back(i, i - 1, Real(1.1) * static_cast<Real>(i));
				triples[m].emplace_back(i, i, Real(1.0) * static_cast<Real>(i));
				triples[m].emplace_back(i, i + 1, Real(1.2) * static_cast<Real>(i));
			}
			triples[m].emplace_back(N - 1, N - 2, Real(-3.0));
			triples[m].emplace_back(N - 1, N - 1, Real(-4.0));
		}
		auto sc = la::SparseCube<Real, MemoryDomain>(triples, N, N);

		la::Matrix<Real, MemoryDomain> u(N, M);
		u.RandomGaussian();

		const auto m = sc * u;
		for (std::size_t k = 0; k < sc.Matrices(); ++k)
		{
			const auto m3 = sc.GetMatrix(k) * u.Column(k);
			const auto err = m3 - m.Column(k);
			ASSERT_LT(err.AbsoluteMaximum(), 1e-7f);
		}
	}

	{
		using Real = double;
		using sm = la::SparseMatrix<Real, MemoryDomain>;
		std::vector<std::vector<typename sm::SparseKeyValueTriple>> triples(M);
		for (std::size_t m = 0; m < M; ++m)
		{
			triples[m].emplace_back(0, 0, -1.0f);
			triples[m].emplace_back(0, 1, -2.0f);
			for (std::size_t i = 1; i < N - 1; ++i)
			{
				triples[m].emplace_back(i, i - 1, Real(1.1) * static_cast<Real>(i));
				triples[m].emplace_back(i, i, Real(1.0) * static_cast<Real>(i));
				triples[m].emplace_back(i, i + 1, Real(1.2) * static_cast<Real>(i));
			}
			triples[m].emplace_back(N - 1, N - 2, Real(-3.0));
			triples[m].emplace_back(N - 1, N - 1, Real(-4.0));
		}
		auto sc = la::SparseCube<Real, MemoryDomain>(triples, N, N);

		la::Matrix<Real, MemoryDomain> u(N, M);
		u.RandomGaussian();

		const auto m = sc * u;
		for (std::size_t k = 0; k < sc.Matrices(); ++k)
		{
			const auto m3 = sc.GetMatrix(k) * u.Column(k);
			const auto err = m3 - m.Column(k);
			ASSERT_LT(err.AbsoluteMaximum(), 1e-15f);
		}
	}
}

TYPED_TEST_P(SparseCubeTests, Multiply)
{
	static constexpr auto N = 10;
	static constexpr auto M = 3;
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	{
		using Real = float;
		using sm = la::SparseMatrix<Real, MemoryDomain>;
		std::vector<std::vector<typename sm::SparseKeyValueTriple>> triples(M);
		for (std::size_t m = 0; m < M; ++m)
		{
			triples[m].emplace_back(0, 0, -1.0f);
			triples[m].emplace_back(0, 1, -2.0f);
			for (std::size_t i = 1; i < N - 1; ++i)
			{
				triples[m].emplace_back(i, i - 1, Real(1.1) * static_cast<Real>(i));
				triples[m].emplace_back(i, i, Real(1.0) * static_cast<Real>(i));
				triples[m].emplace_back(i, i + 1, Real(1.2) * static_cast<Real>(i));
			}
			triples[m].emplace_back(N - 1, N - 2, Real(-3.0));
			triples[m].emplace_back(N - 1, N - 1, Real(-4.0));
		}
		auto sc = la::SparseCube<Real, MemoryDomain>(triples, N, N);

		la::Cube<Real, MemoryDomain> C(N, N, M);
		C.RandomGaussian();

		const auto m = sc * C;
		for (std::size_t k = 0; k < C.Matrices(); ++k)
		{
			const auto m2 = sc.GetMatrix(k) * C.GetMatrix(k);
			const auto err = m2 - m.GetMatrix(k);
			ASSERT_LT(err.AbsoluteMaximum(), 1e-7f);
		}
	}

	{
		using Real = double;
		using sm = la::SparseMatrix<Real, MemoryDomain>;
		std::vector<std::vector<typename sm::SparseKeyValueTriple>> triples(M);
		for (std::size_t m = 0; m < M; ++m)
		{
			triples[m].emplace_back(0, 0, -1.0f);
			triples[m].emplace_back(0, 1, -2.0f);
			for (std::size_t i = 1; i < N - 1; ++i)
			{
				triples[m].emplace_back(i, i - 1, Real(1.1) * static_cast<Real>(i));
				triples[m].emplace_back(i, i, Real(1.0) * static_cast<Real>(i));
				triples[m].emplace_back(i, i + 1, Real(1.2) * static_cast<Real>(i));
			}
			triples[m].emplace_back(N - 1, N - 2, Real(-3.0));
			triples[m].emplace_back(N - 1, N - 1, Real(-4.0));
		}
		auto sc = la::SparseCube<Real, MemoryDomain>(triples, N, N);

		la::Cube<Real, MemoryDomain> C(N, N, M);
		C.RandomGaussian();

		const auto m = sc * C;
		for (std::size_t k = 0; k < C.Matrices(); ++k)
		{
			const auto m2 = sc.GetMatrix(k) * C.GetMatrix(k);
			const auto err = m2 - m.GetMatrix(k);
			ASSERT_LT(err.AbsoluteMaximum(), 1e-15f);
		}
	}
}

TYPED_TEST_P(SparseCubeTests, EmptyMiddleAndTrailingRows)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	using sm = la::SparseMatrix<double, MemoryDomain>;
	std::vector<std::vector<typename sm::SparseKeyValueTriple>> triples(2);
	for (std::size_t m = 0; m < 2; ++m)
	{
		triples[m].emplace_back(0, 0, 1.0);
		triples[m].emplace_back(2, 2, 2.0);
	}
	const auto sc = la::SparseCube<double, MemoryDomain>(triples, 4, 4);
	EXPECT_EQ(sc.Matrices(), 2u);
}

// clang-format off
REGISTER_TYPED_TEST_SUITE_P(SparseCubeTests,
							FromKeyValueTriple,
							Copy,
							Dot,
							Multiply,
							EmptyMiddleAndTrailingRows
							);
// clang-format on
