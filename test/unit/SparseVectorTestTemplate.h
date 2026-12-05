
#pragma once

#include <gtest/gtest.h>

#include "Sparse/Vector/SparseVector.h"

template<typename DomainT>
class SparseVectorTests: public ::testing::Test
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

TYPED_TEST_SUITE_P(SparseVectorTests);

TYPED_TEST_P(SparseVectorTests, FromKeyValuePair)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	{
		using svf = la::SparseVector<float, MemoryDomain>;
		std::vector<typename svf::SparseKeyValuePair> pairs;
		pairs.emplace_back(1, 2.0f);
		pairs.emplace_back(10, 4.0f);
		pairs.emplace_back(12, 1.0f);
		auto v = svf(pairs, 20);
		std::cout << v << std::endl;
	}

	{
		using svd = la::SparseVector<double, MemoryDomain>;
		std::vector<typename svd::SparseKeyValuePair> pairs;
		pairs.emplace_back(1, 2.0);
		pairs.emplace_back(10, 4.0);
		pairs.emplace_back(12, 1.0);
		auto v = svd(pairs, 20);
		std::cout << v << std::endl;
	}

	{
		using svi = la::SparseVector<int, MemoryDomain>;
		std::vector<typename svi::SparseKeyValuePair> pairs;
		pairs.emplace_back(1, 2);
		pairs.emplace_back(10, 4);
		pairs.emplace_back(12, 1);
		auto v = svi(pairs, 20);
		std::cout << v << std::endl;
	}
}

TYPED_TEST_P(SparseVectorTests, Copy)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	{
		using svf = la::SparseVector<float, MemoryDomain>;
		std::vector<typename svf::SparseKeyValuePair> pairs;
		pairs.emplace_back(1, 2.0f);
		pairs.emplace_back(10, 4.0f);
		pairs.emplace_back(12, 1.0f);
		auto v1 = svf(pairs, 20);
		std::cout << v1 << std::endl;

		const svf v2(v1);
		std::cout << v2 << std::endl;
		ASSERT_TRUE(this->AreEqual(v1, v2, 1e-7f));
	}

	{
		using svd = la::SparseVector<double, MemoryDomain>;
		std::vector<typename svd::SparseKeyValuePair> pairs;
		pairs.emplace_back(1, 2.0);
		pairs.emplace_back(10, 4.0);
		pairs.emplace_back(12, 1.0);
		auto v1 = svd(pairs, 20);

		const auto v2(v1);
		ASSERT_TRUE(this->AreEqual(v1, v2, 1e-12));
	}

	{
		using svi = la::SparseVector<int, MemoryDomain>;
		std::vector<typename svi::SparseKeyValuePair> pairs;
		pairs.emplace_back(1, 2);
		pairs.emplace_back(10, 4);
		pairs.emplace_back(12, 1);
		auto v1 = svi(pairs, 20);

		const auto v2(v1);
		ASSERT_TRUE(this->AreEqual(v1, v2, 0));
	}
}

TYPED_TEST_P(SparseVectorTests, Add)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	
	{
		using svf = la::SparseVector<float, MemoryDomain>;
		std::vector<typename svf::SparseKeyValuePair> pairs;
		pairs.emplace_back(1, 2.0f);
		pairs.emplace_back(10, 4.0f);
		pairs.emplace_back(12, 1.0f);
		const auto v1 = svf(pairs, 20);
		const auto v2 = la::LinSpace<float, MemoryDomain>(1.0, 2.0, v1.Size());
		const auto v3 = v1 + v2;
		const auto v4 = v2 + v1;
		const auto v5 = v1.Add(v2, 2.0);

		const auto _v1 = v1.Get();
		const auto _v2 = v2.Get();
		const auto _v3 = v3.Get();
		ASSERT_EQ(_v3.size(), _v1.size());
		for (std::size_t i = 0; i < _v3.size(); ++i)
			ASSERT_FLOAT_EQ(_v3[i], _v1[i] + _v2[i]);
		ASSERT_TRUE(this->AreEqual(v3, v4, 1e-5f));
		const auto _v5 = v5.Get();
		for (std::size_t i = 0; i < _v3.size(); ++i)
			ASSERT_FLOAT_EQ(_v5[i], 2.0f * _v1[i] + _v2[i]);
	}

	{
		using svd = la::SparseVector<double, MemoryDomain>;
		std::vector<typename svd::SparseKeyValuePair> pairs;
		pairs.emplace_back(1, 2.0);
		pairs.emplace_back(10, 4.0);
		pairs.emplace_back(12, 1.0);
		const auto v1 = svd(pairs, 20);
		const auto v2 = la::LinSpace<double, MemoryDomain>(1.0, 2.0, v1.Size());
		const auto v3 = v1 + v2;
		const auto v4 = v2 + v1;
		const auto v5 = v1.Add(v2, 2.0);

		const auto _v1 = v1.Get();
		const auto _v2 = v2.Get();
		const auto _v3 = v3.Get();
		ASSERT_EQ(_v3.size(), _v1.size());
		for (std::size_t i = 0; i < _v3.size(); ++i)
			ASSERT_DOUBLE_EQ(_v3[i], _v1[i] + _v2[i]);
		ASSERT_TRUE(this->AreEqual(v3, v4, 1e-5));
		const auto _v5 = v5.Get();
		for (std::size_t i = 0; i < _v3.size(); ++i)
			ASSERT_DOUBLE_EQ(_v5[i], 2.0 * _v1[i] + _v2[i]);
	}

	{
		if constexpr (la::OnDevice<MemoryDomain>())
			return;
		else
		{
			using svi = la::SparseVector<int, MemoryDomain>;
			std::vector<typename svi::SparseKeyValuePair> pairs;
			pairs.emplace_back(1, 2);
			pairs.emplace_back(10, 4);
			pairs.emplace_back(12, 1);
			const auto v1 = svi(pairs, 20);
			const auto v2 = la::LinSpace<int, MemoryDomain>(1, 10, v1.Size());
			const auto v3 = v1 + v2;
			const auto v4 = v2 + v1;
			const auto v5 = v1.Add(v2, 2.0);

			const auto _v1 = v1.Get();
			const auto _v2 = v2.Get();
			const auto _v3 = v3.Get();
			ASSERT_EQ(_v3.size(), _v1.size());
			for (std::size_t i = 0; i < _v3.size(); ++i)
				ASSERT_EQ(_v3[i], _v1[i] + _v2[i]);
			ASSERT_TRUE(this->AreEqual(v3, v4, 0));
			const auto _v5 = v5.Get();
			for (std::size_t i = 0; i < _v3.size(); ++i)
				ASSERT_EQ(_v5[i], 2 * _v1[i] + _v2[i]);
		}
	}
}

TYPED_TEST_P(SparseVectorTests, Subtract)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	{
		using svf = la::SparseVector<float, MemoryDomain>;
		std::vector<typename svf::SparseKeyValuePair> pairs;
		pairs.emplace_back(1, 2.0f);
		pairs.emplace_back(10, 4.0f);
		pairs.emplace_back(12, 1.0f);
		const auto v1 = svf(pairs, 20);
		const auto v2 = la::LinSpace<float, MemoryDomain>(1.0, 2.0, v1.Size());
		const auto v3 = v1 - v2;
		const auto v4 = v2 - v1;

		const auto _v1 = v1.Get();
		const auto _v2 = v2.Get();
		const auto _v3 = v3.Get();
		const auto _v4 = v4.Get();
		ASSERT_EQ(_v3.size(), _v1.size());
		for (std::size_t i = 0; i < _v3.size(); ++i)
			ASSERT_FLOAT_EQ(_v3[i], _v1[i] - _v2[i]);

		ASSERT_EQ(_v4.size(), _v1.size());
		for (std::size_t i = 0; i < _v4.size(); ++i)
			ASSERT_FLOAT_EQ(_v4[i], _v2[i] - _v1[i]);
	}

	{
		using svd = la::SparseVector<double, MemoryDomain>;
		std::vector<typename svd::SparseKeyValuePair> pairs;
		pairs.emplace_back(1, 2.0);
		pairs.emplace_back(10, 4.0);
		pairs.emplace_back(12, 1.0);
		const auto v1 = svd(pairs, 20);
		const auto v2 = la::LinSpace<double, MemoryDomain>(1.0, 2.0, v1.Size());
		const auto v3 = v1 - v2;
		const auto v4 = v2 - v1;

		const auto _v1 = v1.Get();
		const auto _v2 = v2.Get();
		const auto _v3 = v3.Get();
		const auto _v4 = v4.Get();
		ASSERT_EQ(_v3.size(), _v1.size());
		for (std::size_t i = 0; i < _v3.size(); ++i)
			ASSERT_DOUBLE_EQ(_v3[i], _v1[i] - _v2[i]);

		ASSERT_EQ(_v4.size(), _v1.size());
		for (std::size_t i = 0; i < _v4.size(); ++i)
			ASSERT_DOUBLE_EQ(_v4[i], _v2[i] - _v1[i]);
	}

	{
		if constexpr (la::OnDevice<MemoryDomain>())
			return;
		else
		{
			using svi = la::SparseVector<int, MemoryDomain>;
			std::vector<typename svi::SparseKeyValuePair> pairs;
			pairs.emplace_back(1, 2);
			pairs.emplace_back(10, 4);
			pairs.emplace_back(12, 1);
			const auto v1 = svi(pairs, 20);
			const auto v2 = la::LinSpace<int, MemoryDomain>(1, 10, v1.Size());
			const auto v3 = v1 - v2;
			const auto v4 = v2 - v1;

			const auto _v1 = v1.Get();
			const auto _v2 = v2.Get();
			const auto _v3 = v3.Get();
			const auto _v4 = v4.Get();
			ASSERT_EQ(_v3.size(), _v1.size());
			for (std::size_t i = 0; i < _v3.size(); ++i)
				ASSERT_EQ(_v3[i], _v1[i] - _v2[i]);

			ASSERT_EQ(_v4.size(), _v1.size());
			for (std::size_t i = 0; i < _v4.size(); ++i)
				ASSERT_EQ(_v4[i], _v2[i] - _v1[i]);
		}
	}
}

// clang-format off
REGISTER_TYPED_TEST_SUITE_P(SparseVectorTests,
							FromKeyValuePair,
							Copy,
							Add,
							Subtract
							);
// clang-format on
