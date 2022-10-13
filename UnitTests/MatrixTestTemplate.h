
#pragma once

#include <gtest/gtest.h>

#include "Matrix.h"
#include "Traits.h"

template<typename ProviderT>
class MatrixTests: public ::testing::Test
{
public:
	template<typename T, la::Provider U>
	static constexpr bool AreEqual(const la::Matrix<T, U>& lhs, const la::Matrix<T, U>& rhs) noexcept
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
			if (std::abs(_lhs[i] - _rhs[i]) > Traits<T>::tolerance)
				return false;
		}

		return true;
	}
};

TYPED_TEST_SUITE_P(MatrixTests);

TYPED_TEST_P(MatrixTests, Allocation)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	la::Matrix<float, Provider> m1(10, 5, 1.2345f);
	la::Matrix<double, Provider> m2(10, 5, 1.2345);
	la::Matrix<int, Provider> m3(10, 5, 4);
}

TYPED_TEST_P(MatrixTests, Copy)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	la::Matrix<float, Provider> m1(10, 5, 1.2345f);
	la::Matrix<float, Provider> m2(m1);

	ASSERT_TRUE(this->AreEqual(m1, m2));

	la::Matrix<double, Provider> m3(10, 5, 1.2345);
	la::Matrix<double, Provider> m4(m3);

	ASSERT_TRUE(this->AreEqual(m3, m4));

	la::Matrix<int, Provider> m5(10, 5, 10);
	la::Matrix<int, Provider> m6(m5);

	ASSERT_TRUE(this->AreEqual(m5, m6));
}

TYPED_TEST_P(MatrixTests, Eye)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	const auto v = la::Eye<float, Provider>(128);

	auto _v = v.Get();
	for (size_t i = 0; i < v.Rows(); ++i)
		ASSERT_TRUE(std::fabs(_v[i + v.Rows() * i] - 1.0f) <= 5e-16f);
}

TYPED_TEST_P(MatrixTests, Linspace)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	la::Matrix<float, Provider> v = la::LinSpace<float, Provider>(0.0f, 1.0f, 10, 10);

	auto _v = v.Get();
	ASSERT_TRUE(std::fabs(_v[0] - 0.0f) <= 1e-7f);
	ASSERT_TRUE(std::fabs(_v[_v.size() - 1] - 1.0f) <= 1e-7f);
}

TYPED_TEST_P(MatrixTests, RandomUniform)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	const auto v = la::RandomUniform<float, Provider>(10, 10, 1234);

	auto _v = v.Get();
	for (const auto& iter : _v)
		ASSERT_TRUE(iter >= 0.0f && iter <= 1.0f);
}

TYPED_TEST_P(MatrixTests, RandomGaussian)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	la::Matrix<float, Provider> v = la::RandomGaussian<float, Provider>(10, 10, 1234);
}

TYPED_TEST_P(MatrixTests, GetColumn)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	la::Matrix<float, Provider> m1(10, 5, 1.2345f);

	for (unsigned j = 0; j < m1.Cols(); ++j)
	{
		auto col = m1.Get(j);

		ASSERT_EQ(static_cast<unsigned>(col.size()), m1.Rows());
		for (size_t i = 0; i < col.size(); ++i)
			ASSERT_TRUE(std::fabs(col[i] - 1.2345f) <= 1e-7f);
	}
}

TYPED_TEST_P(MatrixTests, SetColumn)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	la::Matrix<float, Provider> m1(10, 5, 1.2345f);

	auto _m1 = m1.Get();

	const la::Vector<float, Provider> v1(10, 2.3456f);

	auto _v1 = v1.Get();
	m1.SetColumn(v1, 3);

	for (unsigned j = 0; j < m1.Cols(); ++j)
	{
		auto col = m1.Get(j);

		ASSERT_EQ(static_cast<unsigned>(col.size()), m1.Rows());

		if (j != 3)
		{
			for (size_t i = 0; i < col.size(); ++i)
				ASSERT_TRUE(std::fabs(col[i] - _m1[i + m1.Rows() * j]) <= 1e-7f);
		}
		else
		{
			for (size_t i = 0; i < col.size(); ++i)
				ASSERT_TRUE(std::fabs(col[i] - _v1[i]) <= 1e-7f);
		}
	}
}

TYPED_TEST_P(MatrixTests, RandomShuffle)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	la::Matrix<float, Provider> m = la::RandomGaussian<float, Provider>(10, 20, 1234);

	auto _m1 = m.Get();

	m.RandomShuffleColumns(2345);
	auto _m2 = m.Get();

	// check columns have been permuted, not changing rows
	for (size_t j = 0; j < m.Cols(); ++j)
	{
		size_t j2 = 0;
		bool found = false;
		for (; j2 < m.Cols(); ++j2)
		{
			if (std::fabs(_m2[0 + j2 * m.Rows()] - _m1[0 + j * m.Rows()]) < 1e-12f)
			{
				found = true;
				break;
			}
		}
		ASSERT_TRUE(found);

		for (size_t i = 0; i < m.Rows(); ++i)
			ASSERT_DOUBLE_EQ(_m2[i + j2 * m.Rows()], _m1[i + j * m.Rows()]);
	}
}

TYPED_TEST_P(MatrixTests, RandomShufflePair)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	la::Matrix<float, Provider> m = la::RandomGaussian<float, Provider>(10, 20, 1234);
	la::Matrix<float, Provider> n = la::RandomGaussian<float, Provider>(15, 20, 1234);

	auto _m1 = m.Get();
	auto _n1 = n.Get();

	la::RandomShuffleColumnsPair<float, Provider>(m, n, 2345);
	auto _m2 = m.Get();
	auto _n2 = n.Get();

	// check columns have been permuted, not changing rows
	for (size_t j = 0; j < m.Cols(); ++j)
	{
		size_t j2 = 0;
		bool found = false;
		for (; j2 < m.Cols(); ++j2)
		{
			if (std::fabs(_m2[0 + j2 * m.Rows()] - _m1[0 + j * m.Rows()]) < 1e-12f)
			{
				found = true;
				break;
			}
		}
		ASSERT_TRUE(found);

		size_t k2 = 0;
		found = false;
		for (; k2 < m.Cols(); ++k2)
		{
			if (std::fabs(_n2[0 + k2 * n.Rows()] - _n1[0 + j * n.Rows()]) < 1e-12f)
			{
				found = true;
				break;
			}
		}
		ASSERT_TRUE(found);
		ASSERT_EQ(k2, j2);

		for (size_t i = 0; i < m.Rows(); ++i)
		{
			ASSERT_DOUBLE_EQ(_m2[i + j2 * m.Rows()], _m1[i + j * m.Rows()]);
			ASSERT_DOUBLE_EQ(_n2[i + j2 * n.Rows()], _n1[i + j * n.Rows()]);
		}
	}
}

TYPED_TEST_P(MatrixTests, SubMatrix)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	la::Matrix<float, Provider> m = la::RandomGaussian<float, Provider>(10, 20, 1234);

	const size_t nStart = 4;
	const size_t nEnd = 17;
	la::Matrix<float, Provider> n(m, nStart, nEnd);

	ASSERT_EQ(n.Rows(), m.Rows());
	ASSERT_EQ(n.Cols(), nEnd - nStart);

	auto _m = m.Get();
	auto _n = n.Get();

	for (size_t i = 0; i < m.Rows(); ++i)
	{
		for (size_t j = nStart; j < nEnd; ++j)
		{
			ASSERT_DOUBLE_EQ(_m[i + j * m.Rows()], _n[i + (j - nStart) * n.Rows()]);
		}
	}
}

TYPED_TEST_P(MatrixTests, Scale)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	la::Matrix<float, Provider> m = la::RandomGaussian<float, Provider>(10, 20, 1234);
	const auto _m1 = m.Get();
	m *= 2.0f;
	const auto _m2 = m.Get();
	for (std::size_t i = 0; i < _m1.size(); ++i)
		ASSERT_FLOAT_EQ(_m1[i] * 2.0f, _m2[i]);
}

TYPED_TEST_P(MatrixTests, ElementWiseProduct)
{
	static constexpr auto Provider = static_cast<la::Provider>(TypeParam::value);
	la::Matrix<float, Provider> m1 = la::RandomGaussian<float, Provider>(10, 20, 1234);
	la::Matrix<float, Provider> m2 = la::RandomGaussian<float, Provider>(10, 20, 1234);
	const auto _m1 = m1.Get();
	const auto _m2 = m2.Get();
	m1.ElementWiseProduct(m2);
	const auto _m3 = m1.Get();
	for (std::size_t i = 0; i < _m1.size(); ++i)
		ASSERT_FLOAT_EQ(_m1[i] * _m2[i], _m3[i]);
}

// clang-format off
REGISTER_TYPED_TEST_SUITE_P(MatrixTests,
							Allocation,
							Copy,
							Eye,
							Linspace,
							RandomUniform,
							RandomGaussian,
							GetColumn,
							SetColumn,
							RandomShuffle,
							RandomShufflePair,
							SubMatrix,
							Scale,
							ElementWiseProduct
							);
// clang-format on
