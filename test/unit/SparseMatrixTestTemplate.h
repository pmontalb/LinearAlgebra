
#pragma once

#include <gtest/gtest.h>

#include "Sparse/Matrix/SparseMatrix.h"


template<typename DomainT>
class SparseMatrixTests: public ::testing::Test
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

TYPED_TEST_SUITE_P(SparseMatrixTests);

TYPED_TEST_P(SparseMatrixTests, FromKeyValueTriple)
{
	static constexpr auto N = 10;

	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	{
		using sm = la::SparseMatrix<float, MemoryDomain>;
		std::vector<typename sm::SparseKeyValueTriple> triples;
		triples.emplace_back(0, 0, -1.0f);
		triples.emplace_back(0, 1, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
		{
			if (i % 2)
				continue;
			triples.emplace_back(i, i - 1, 1.1f * static_cast<float>(i));
			triples.emplace_back(i, i, 1.0f * static_cast<float>(i));
			triples.emplace_back(i, i + 1, 1.2f * static_cast<float>(i));
		}
		triples.emplace_back(N - 1, N - 2, -3.0f);
		triples.emplace_back(N - 1, N - 1, -4.0f);
		auto m = sm(triples, N, N);
		std::cout << m << std::endl;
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
		auto m = sm(triples, N, N);
		std::cout << m << std::endl;
	}
}

TYPED_TEST_P(SparseMatrixTests, Copy)
{
	static constexpr auto N = 10;
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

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
		std::cout << m1 << std::endl;

		const sm m2(m1);
		std::cout << m2 << std::endl;
		ASSERT_TRUE(this->AreEqual(m1, m2, 1e-7f));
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
		std::cout << m1 << std::endl;

		const sm m2(m1);
		std::cout << m2 << std::endl;
		ASSERT_TRUE(this->AreEqual(m1, m2, 1e-15));
	}
}

TYPED_TEST_P(SparseMatrixTests, Dot)
{
	static constexpr auto N = 10;
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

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
		auto m = sm(triples, N, N);
		const auto v = la::LinSpace<float, MemoryDomain>(1.0f, 2.0f, m.Rows());

		auto x1 = m * v;
		auto x2 = m.AsDense() * v;
		ASSERT_TRUE(this->AreEqual(x1, x2, 3.82e-6f));

		auto x3 = m.Dot(v, la::MatrixOperation::Transpose);
		auto x4 = m.AsDense().Dot(v, la::MatrixOperation::Transpose);
		ASSERT_TRUE(this->AreEqual(x3, x4, 3.82e-6f));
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
		auto m = sm(triples, N, N);
		const auto v = la::LinSpace<double, MemoryDomain>(1.0, 2.0, m.Rows());

		auto x1 = m * v;
		auto x2 = m.AsDense() * v;
		ASSERT_TRUE(this->AreEqual(x1, x2, 3.56e-15));

		auto x3 = m.Dot(v, la::MatrixOperation::Transpose);
		auto x4 = m.AsDense().Dot(v, la::MatrixOperation::Transpose);
		ASSERT_TRUE(this->AreEqual(x3, x4, 3.56e-15));

		// View SpMV (no thirdPartyHandle owned by view)
		la::SparseMatrixView<const double, MemoryDomain> mView = m;
		ASSERT_EQ(mView.ThirdPartyHandle(), 0u);
		auto x5 = mView * v;
		ASSERT_TRUE(this->AreEqual(x5, x2, 3.56e-15));
	}
}

TYPED_TEST_P(SparseMatrixTests, Multiply)
{
	static constexpr auto N = 10;
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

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

		auto x1 = m1 * m2;
		auto x2 = m1.AsDense() * m2;
		ASSERT_TRUE(this->AreEqual(x1, x2, 3.82e-6f));

		auto x3 = m1.Multiply(m2, la::MatrixOperation::Transpose);
		auto x4 = m1.AsDense().Multiply(m2, la::MatrixOperation::Transpose);
		ASSERT_TRUE(this->AreEqual(x3, x4, 3.82e-6f));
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

		auto x1 = m1 * m2;
		auto x2 = m1.AsDense() * m2;
		ASSERT_TRUE(this->AreEqual(x1, x2, 2e-14));

		auto x3 = m1.Multiply(m2, la::MatrixOperation::Transpose);
		auto x4 = m1.AsDense().Multiply(m2, la::MatrixOperation::Transpose);
		ASSERT_TRUE(this->AreEqual(x3, x4, 2e-14));

		// View SpMM (no thirdPartyHandle owned by view)
		la::SparseMatrixView<const double, MemoryDomain> m1View = m1;
		ASSERT_EQ(m1View.ThirdPartyHandle(), 0u);
		auto x5 = m1View * m2;
		ASSERT_TRUE(this->AreEqual(x5, x2, 2e-14));
	}
}

TYPED_TEST_P(SparseMatrixTests, Move)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	using sm = la::SparseMatrix<double, MemoryDomain>;
	std::vector<typename sm::SparseKeyValueTriple> triples;
	triples.emplace_back(0, 0, 2.0);
	triples.emplace_back(1, 1, 3.0);
	sm m1(triples, 2, 2);
	sm m2(std::move(m1));
	EXPECT_EQ(m2.Rows(), 2u);
	EXPECT_EQ(m2.Cols(), 2u);
}

// clang-format off
REGISTER_TYPED_TEST_SUITE_P(SparseMatrixTests,
							FromKeyValueTriple,
							Copy,
							Dot,
							Multiply,
							Move
							);
// clang-format on
