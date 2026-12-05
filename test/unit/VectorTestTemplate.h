
#pragma once

#include <gtest/gtest.h>

#include "Dense/Vector/Vector.h"

#include "Traits.h"

template<typename DomainT>
class VectorTests: public ::testing::Test
{
public:
	template<typename T, la::MemoryDomain U>
	static constexpr bool AreEqual(const la::Vector<T, U>& lhs, const la::Vector<T, U>& rhs) noexcept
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

TYPED_TEST_SUITE_P(VectorTests);

TYPED_TEST_P(VectorTests, Allocation)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Vector<float, MemoryDomain> v1(10, 1.2345f);
	la::Vector<double, MemoryDomain> v2(10, 1.2345);
}

TYPED_TEST_P(VectorTests, Copy)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	la::Vector<float, MemoryDomain> v1(10, 1.2345f);
	la::Vector<float, MemoryDomain> v2(v1);
	ASSERT_TRUE(this->AreEqual(v1, v2));

	la::Vector<double, MemoryDomain> v3(10, 1.2345);
	la::Vector<double, MemoryDomain> v4(v3);
	ASSERT_TRUE(this->AreEqual(v3, v4));

	la::Vector<int, MemoryDomain> v5(10, 7);
	la::Vector<int, MemoryDomain> v6(v5);
	ASSERT_TRUE(this->AreEqual(v5, v6));
}

TYPED_TEST_P(VectorTests, BracketOperator)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	if constexpr (la::OnHost<MemoryDomain>())
	{
		la::Vector<float, MemoryDomain> v1(10, 1.2345f);
		v1[4] = 2.0;

		const auto v2 = v1;
		std::cout << v2[0];

		auto _v = v1.Get();
		ASSERT_FLOAT_EQ(_v[4], 2.0);
	}
}

TYPED_TEST_P(VectorTests, LinSpace)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	auto v = la::LinSpace<float, MemoryDomain>(0.0, 1.0, 10);

	auto _v = v.Get();
	ASSERT_TRUE(std::fabs(_v[0] - 0.0f) <= 1e-7f);
	ASSERT_TRUE(std::fabs(_v[_v.size() - 1] - 1.0f) <= 1e-7f);
}

TYPED_TEST_P(VectorTests, RandomUniform)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	auto v = la::RandomUniform<float, MemoryDomain>(10ul, 1234u);

	auto _v = v.Get();
	for (const auto& iter : _v)
		ASSERT_TRUE(iter >= 0.0f && iter <= 1.0f);
}

TYPED_TEST_P(VectorTests, RandomGaussian)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	auto v = la::RandomGaussian<float, MemoryDomain>(10ul, 1234u);
	std::cout << v << std::endl;
}

TYPED_TEST_P(VectorTests, RandomShuffle)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	la::Vector<float, MemoryDomain> v = la::RandomGaussian<float, MemoryDomain>(10ul, 1234u);

	auto _v1 = v.Get();

	std::cout << v << std::endl;
	if constexpr (la::OnHost<MemoryDomain>())
		v.RandomShuffle(20200);
	else
		v.RandomShuffle(2020);
	std::cout << v << std::endl;
	auto _v2 = v.Get();
	auto _v3 = v.Get();

	std::sort(_v1.begin(), _v1.end());
	std::sort(_v2.begin(), _v2.end());

	for (size_t i = 0; i < _v2.size(); ++i)
	{
		ASSERT_DOUBLE_EQ(_v1[i], _v2[i]);
		ASSERT_NE(_v1[i], _v3[i]) << i;
	}
}

TYPED_TEST_P(VectorTests, RandomShufflePair)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	auto u = la::RandomGaussian<float, MemoryDomain>(10ul, 1234u);
	auto v = la::RandomGaussian<float, MemoryDomain>(10ul, 1234u);

	auto _u1 = v.Get();
	auto _v1 = v.Get();

	if constexpr (la::OnHost<MemoryDomain>())
		la::RandomShufflePair(u, v, 20200);
	else
		la::RandomShufflePair(u, v, 2020);
	auto _u2 = u.Get();
	auto _u3 = u.Get();
	auto _v2 = v.Get();
	auto _v3 = v.Get();

	std::sort(_v1.begin(), _v1.end());
	std::sort(_v2.begin(), _v2.end());
	std::sort(_u1.begin(), _u1.end());
	std::sort(_u2.begin(), _u2.end());
	for (size_t i = 0; i < _v2.size(); ++i)
	{
		ASSERT_DOUBLE_EQ(_u1[i], _u2[i]);
		ASSERT_DOUBLE_EQ(_v1[i], _v2[i]);
		ASSERT_NE(_u1[i], _u3[i]);
		ASSERT_NE(_v1[i], _v3[i]);

		// check permutation used the same indices
		unsigned j = 0;
		bool found = false;
		for (; j < _u2.size(); ++j)
		{
			if (std::fabs(_u3[j] - _u1[i]) < 1e-12f)
			{
				found = true;
				break;
			}
		}
		ASSERT_TRUE(found);

		unsigned k = 0;
		found = false;
		for (; k < _v2.size(); ++k)
		{
			if (std::fabs(_v3[k] - _v1[i]) < 1e-12f)
			{
				found = true;
				break;
			}
		}
		ASSERT_TRUE(found);
		ASSERT_EQ(j, k);
	}
}

TYPED_TEST_P(VectorTests, EuclideanNorm)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	auto u = la::RandomGaussian<float, MemoryDomain>(10ul, 1234u);

	auto _u = u.Get();

	auto norm = u.EuclideanNorm();
	float normCpu = 0.0;
	for (auto& x : _u)
		normCpu += x * x;
	ASSERT_NEAR(normCpu, norm * norm, 1.91e-6);
}

TYPED_TEST_P(VectorTests, Add)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	la::Vector<float, MemoryDomain> v1 = la::LinSpace<float, MemoryDomain>(-1.0, 1.0, 100);

	auto _v1 = v1.Get();

	la::Vector<float, MemoryDomain> v2 = la::RandomUniform<float, MemoryDomain>(v1.Size(), 1234u);

	auto _v2 = v2.Get();

	auto v3 = v1 + v2;

	auto _v3 = v3.Get();

	for (size_t i = 0; i < v1.Size(); ++i)
		ASSERT_TRUE(std::fabs(_v3[i] - _v1[i] - _v2[i]) <= 1e-7f);

	auto v4 = v1.Add(v2, 2.0);

	auto _v4 = v4.Get();

	for (size_t i = 0; i < v1.Size(); ++i)
		ASSERT_TRUE(std::fabs(_v4[i] - _v1[i] - 2.0f * _v2[i]) <= 1.2e-7f);

	la::Vector<int, MemoryDomain> v5(32, 5);

	auto _v5 = v5.Get();

	la::Vector<int, MemoryDomain> v6(32, 7);

	auto _v6 = v6.Get();

	auto v7 = v5.Add(v6, 3);

	auto _v7 = v7.Get();

	for (size_t i = 0; i < v7.Size(); ++i)
		ASSERT_EQ(_v7[i], _v5[i] + 3 * _v6[i]);

	auto v8 = v5.Add(v6, -2);

	auto _v8 = v8.Get();

	for (size_t i = 0; i < v7.Size(); ++i)
		ASSERT_EQ(_v8[i], _v5[i] - 2 * _v6[i]);

	v5.AddEqual(v6, +10);

	auto _v5New = v5.Get();

	for (size_t i = 0; i < v7.Size(); ++i)
		ASSERT_EQ(_v5New[i], _v5[i] + 10 * _v6[i]);
}

TYPED_TEST_P(VectorTests, Reciprocal)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	la::Vector<float, MemoryDomain> v1 = la::LinSpace<float, MemoryDomain>(1.0, 2.0, 100);

	auto _v1 = v1.Get();

	v1.Reciprocal();
	auto _v2 = v1.Get();

	for (size_t i = 0; i < v1.Size(); ++i)
		ASSERT_NEAR(1.0f / _v1[i], _v2[i], 1e-7);
}

TYPED_TEST_P(VectorTests, Scale)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	la::Vector<float, MemoryDomain> v1 = la::LinSpace<float, MemoryDomain>(-1.0, 1.0, 100);

	auto _v1 = v1.Get();

	v1.Scale(2.0);
	auto _v2 = v1.Get();

	for (size_t i = 0; i < v1.Size(); ++i)
		ASSERT_TRUE(std::fabs(2.0f * _v1[i] - _v2[i]) <= 1e-7f);
}

TYPED_TEST_P(VectorTests, ElementWiseProduct)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	la::Vector<float, MemoryDomain> v1 = la::LinSpace<float, MemoryDomain>(-1.0, 1.0, 100);
	auto _v1 = v1.Get();

	la::Vector<float, MemoryDomain> v2 = la::RandomUniform<float, MemoryDomain>(v1.Size(), 1234u);
	auto _v2 = v2.Get();

	auto v3 = v1 % v2;
	std::cout << v3 << std::endl;
	auto _v3 = v3.Get();

	for (size_t i = 0; i < v1.Size(); ++i)
		ASSERT_TRUE(std::fabs(_v3[i] - _v1[i] * _v2[i]) <= 1e-7f);
}

TYPED_TEST_P(VectorTests, Sum)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	la::Vector<float, MemoryDomain> v1 = la::RandomGaussian<float, MemoryDomain>(100);
	v1.ElementWiseProduct(v1);
	auto _v1 = v1.Get();

	auto sum = v1.Sum();
	auto sumCpu = std::accumulate(_v1.begin(), _v1.end(), 0.0f);
	ASSERT_FLOAT_EQ(sum, sumCpu);
	ASSERT_GT(sum, 0.0f);
}

TYPED_TEST_P(VectorTests, MinMax)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	la::Vector<float, MemoryDomain> v1 = la::RandomGaussian<float, MemoryDomain>(10);
	std::cout << v1 << std::endl;
	auto _v1 = v1.Get();

	auto min = v1.Minimum();
	auto minCpu = *std::min_element(_v1.begin(), _v1.end());
	ASSERT_FLOAT_EQ(min, minCpu);

	auto max = v1.Maximum();
	auto maxCpu = *std::max_element(_v1.begin(), _v1.end());
	ASSERT_FLOAT_EQ(max, maxCpu);

	auto absMin = v1.AbsoluteMinimum();
	auto absMinCpu = std::abs(*std::min_element(_v1.begin(), _v1.end(), [](const auto x, const auto y) { return std::abs(x) < std::abs(y); }));
	ASSERT_FLOAT_EQ(absMin, absMinCpu);

	auto absMax = v1.AbsoluteMaximum();
	auto absMaxCpu = std::abs(*std::max_element(_v1.begin(), _v1.end(), [](const auto x, const auto y) { return std::abs(x) < std::abs(y); }));
	ASSERT_FLOAT_EQ(absMax, absMaxCpu);

	auto absMinIdx = v1.AbsoluteMinimumIndex();
	auto absMinIdxCpu = std::min_element(_v1.begin(), _v1.end(), [](const auto x, const auto y) { return std::abs(x) < std::abs(y); });
	ASSERT_EQ(absMinIdx, std::distance(_v1.begin(), absMinIdxCpu));

	auto absMaxIdx = v1.AbsoluteMaximumIndex();
	auto absMaxIdxCpu = std::max_element(_v1.begin(), _v1.end(), [](const auto x, const auto y) { return std::abs(x) < std::abs(y); });
	ASSERT_EQ(absMaxIdx, std::distance(_v1.begin(), absMaxIdxCpu));
}

TYPED_TEST_P(VectorTests, Serialization)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	la::Vector<float, MemoryDomain> v1 = la::RandomGaussian<float, MemoryDomain>(10);
	std::cout << v1 << std::endl;
	v1.ToBinaryFile("v1.npy");

	la::Vector<float, MemoryDomain> v2(15, 0.78f);
	v2.FromBinaryFile("v1.npy");
	std::cout << v2 << std::endl;
	ASSERT_TRUE(this->AreEqual(v1, v2));

	la::Vector<double, MemoryDomain> v3 = la::RandomGaussian<double, MemoryDomain>(10);
	std::cout << v3 << std::endl;
	v3.ToBinaryFile("v3.npz", true);

	la::Vector<double, MemoryDomain> v4(15, 0.78);
	v4.FromBinaryFile("v3.npz", true);
	std::cout << v4 << std::endl;
	ASSERT_TRUE(this->AreEqual(v3, v4));

	la::Vector<int, MemoryDomain> v5 = la::LinSpace<int, MemoryDomain>(1, 100, 10ul);
	std::cout << v5 << std::endl;
	v5.ToBinaryFile("v5.npy");

	la::Vector<int, MemoryDomain> v6(15, 42);
	v6.FromBinaryFile("v5.npy");
	std::cout << v6 << std::endl;
	ASSERT_TRUE(this->AreEqual(v5, v6));
}

// clang-format off
REGISTER_TYPED_TEST_SUITE_P(VectorTests,
							Allocation,
							Copy,
							BracketOperator,
							LinSpace,
							RandomUniform,
							RandomGaussian,
							RandomShuffle,
							RandomShufflePair,
							EuclideanNorm,
							Add,
							Reciprocal,
							Scale,
							ElementWiseProduct,
							Sum,
							MinMax,
							Serialization
							);
// clang-format on
