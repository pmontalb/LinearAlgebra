
#pragma once

#include <gtest/gtest.h>

#include "Dense/Tensor/Tensor.h"
#include "Traits.h"

#include "IgnoreWarning.h"

template<typename DomainT>
class CubeTests: public ::testing::Test
{
public:
	template<typename T, typename U, typename V>
	static constexpr bool AreEqual(const T& lhs, const U& rhs, const V tolerance) noexcept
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
			if (std::abs(_lhs[i] - _rhs[i]) > static_cast<decltype(_lhs[i])>(tolerance))
			{
				std::cout << "i=" << i << " | lhs=" << _lhs[i] << " | rhs=" << _rhs[i] << " | diff=" << std::abs(_lhs[i] - _rhs[i]) << std::endl;
				return false;
			}
		}

		return true;
	}
};

TYPED_TEST_SUITE_P(CubeTests);

TYPED_TEST_P(CubeTests, Allocation)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Cube<float, MemoryDomain> c1(10, 5, 4, 1.2345f);
	la::Cube<double, MemoryDomain> c2(10, 5, 4, 1.2345);
	la::Cube<int, MemoryDomain> c3(10, 5, 4, 10);
}

TYPED_TEST_P(CubeTests, Copy)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Cube<float, MemoryDomain> m1(10, 5, 2, 1.2345f);
	la::Cube<float, MemoryDomain> m2(m1);

	ASSERT_TRUE(this->AreEqual(m1, m2, 1e-7f));

	la::Cube<double, MemoryDomain> m3(10, 5, 3, 1.2345);
	la::Cube<double, MemoryDomain> m4(m3);

	ASSERT_TRUE(this->AreEqual(m3, m4, 1e-7));

	la::Cube<int, MemoryDomain> m5(10, 5, 7, 10);
	la::Cube<int, MemoryDomain> m6(m5);

	ASSERT_TRUE(this->AreEqual(m5, m6, 0));
}

TYPED_TEST_P(CubeTests, BracketOperator)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	if constexpr (la::OnHost<MemoryDomain>())
	{
		la::Cube<float, MemoryDomain> m1(10, 12, 6, 1.2345f);
		m1[4] = 2.0;

		const auto v2 = m1;
		std::cout << v2[0];

		auto _v = m1.Get();
		ASSERT_FLOAT_EQ(_v[4], 2.0);

		m1(1, 5, 2) = 4;
		std::cout << v2(2, 4, 0);

		_v = m1.Get();
		ASSERT_FLOAT_EQ(_v[1 + 5 * m1.Rows() + 2 * m1.Rows() * m1.Cols()], 4.0);
	}
}

TYPED_TEST_P(CubeTests, Linspace)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Cube<float, MemoryDomain> v = la::LinSpace<float, MemoryDomain>(0.0f, 1.0f, 10, 10, 2);

	auto _v = v.Get();
	__START_IGNORING_WARNINGS__
	__IGNORE_WARNING__("-Wnull-dereference")
	ASSERT_TRUE(std::fabs(_v[0] - 0.0f) <= 1e-7f);
	ASSERT_TRUE(std::fabs(_v[_v.size() - 1] - 1.0f) <= 1e-7f);
	__STOP_IGNORING_WARNINGS__
}

TYPED_TEST_P(CubeTests, RandomUniform)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	const auto v = la::RandomUniform<float, MemoryDomain>(10, 10, 2, 1234);

	auto _v = v.Get();
	for (const auto& iter : _v)
		ASSERT_TRUE(iter >= 0.0f && iter <= 1.0f);
}

TYPED_TEST_P(CubeTests, RandomGaussian)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Cube<float, MemoryDomain> v = la::RandomGaussian<float, MemoryDomain>(10, 10, 2, 1234);
}

TYPED_TEST_P(CubeTests, GetMatrix)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Cube<float, MemoryDomain> m1(10, 5, 2, 1.2345f);

	for (std::size_t k = 0; k < m1.Matrices(); ++k)
	{
		auto col = m1.GetMatrix(k).Get();

		ASSERT_EQ(col.size(), m1.Rows() * m1.Cols());
		for (std::size_t i = 0; i < col.size(); ++i)
			ASSERT_TRUE(std::fabs(col[i] - 1.2345f) <= 1e-7f);
	}
}

TYPED_TEST_P(CubeTests, SetMatrix)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Cube<float, MemoryDomain> m1(10, 5, 4, 1.2345f);

	auto _m1 = m1.Get();

	const la::Matrix<float, MemoryDomain> v1(10, 5, 2.3456f);

	auto _v1 = v1.Get();
	m1.GetMatrix(3) = v1;

	for (unsigned k = 0; k < m1.Matrices(); ++k)
	{
		auto mat = m1.GetMatrix(k).Get();

		ASSERT_EQ(mat.size(), m1.Rows() * m1.Cols());

		if (k != 3)
		{
			for (std::size_t i = 0; i < m1.Rows(); ++i)
				for (std::size_t j = 0; j < m1.Cols(); ++j)
					ASSERT_TRUE(std::fabs(mat[i + j * m1.Rows()] - _m1[i + j * m1.Rows() + k * m1.Rows() * m1.Cols()]) <= 1e-7f);
		}
		else
		{
			for (std::size_t i = 0; i < mat.size(); ++i)
				ASSERT_TRUE(std::fabs(mat[i] - _v1[i]) <= 1e-7f);
		}
	}
}

TYPED_TEST_P(CubeTests, KroneckerProduct)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	static constexpr auto nCubes = 64;

	la::Matrix<float, MemoryDomain> u(128, nCubes, 1.0);
	u.RandomUniform();
	auto _u = u.Get();

	la::Matrix<float, MemoryDomain> v(32, nCubes, 2.0);
	v.RandomGaussian();
	auto _v = v.Get();

	la::Cube<float, MemoryDomain> A = la::KroneckerProduct(u, v, 1.0f);
	auto _A = A.Get();
	ASSERT_EQ(A.Rows(), u.Rows());
	ASSERT_EQ(A.Cols(), v.Rows());
	ASSERT_EQ(A.Matrices(), nCubes);

	for (std::size_t k = 0; k < nCubes; ++k)
	{
		for (std::size_t i = 0; i < A.Rows(); ++i)
		{
			for (std::size_t j = 0; j < A.Cols(); ++j)
			{
				const auto expected = _u[i + k * u.Rows()] * _v[j + k * v.Rows()];
				ASSERT_NEAR(_A[i + A.Rows() * j + A.Rows() * A.Cols() * k], expected, 5e-7) << "(" << i << ", " << j << ", " << k << ")";
			}
		}
	}
}

TYPED_TEST_P(CubeTests, CubeWiseSum)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Cube<double, MemoryDomain> T(17, 7, 21);
	T.RandomGaussian();

	const auto _T = T.Get();
	const auto cubeSum = T.CubeWiseSum();
	const auto _cubeSum = cubeSum.Get();

	ASSERT_EQ(cubeSum.Rows(), T.Rows());
	ASSERT_EQ(cubeSum.Cols(), T.Cols());
	for (std::size_t i = 0; i < T.Rows(); ++i)
	{
		for (std::size_t j = 0; j < T.Cols(); ++j)
		{
			double goldenCubeSum = 0.0;
			for (std::size_t k = 0; k < T.Matrices(); ++k)
				goldenCubeSum += _T[i + j * T.Rows() + k * T.Rows() * T.Cols()];

			ASSERT_NEAR(goldenCubeSum, _cubeSum[i + j * T.Rows()], 1e-12) << "i=" << i << "; j=" << j << "; idx=" << i + j * T.Rows() << "; sum=" << _cubeSum[i + j * T.Rows()];
		}
	}
}

TYPED_TEST_P(CubeTests, BatchedMultiply)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	// single batch
	{
		la::Cube<float, MemoryDomain> T1(4, 3, 1);
		T1.RandomGaussian();

		la::Cube<float, MemoryDomain> T2(3, 5, 1);
		T2.RandomGaussian();

		auto A = T1.BatchedMultiply(T2);

		auto A2 = T1.GetMatrix(0) * T2.GetMatrix(0);
		ASSERT_EQ(A.Rows(), A2.Rows());
		ASSERT_EQ(A.Cols(), A2.Cols());
		ASSERT_EQ(A.Matrices(), 1);
		ASSERT_TRUE(this->AreEqual(A, A2, 1e-8f));

		auto A3 = T1.BatchedMultiply(T2.GetMatrix(0));
		ASSERT_EQ(A.Rows(), A2.Rows());
		ASSERT_EQ(A.Cols(), A2.Cols());
		ASSERT_EQ(A.Matrices(), A3.Matrices());
		ASSERT_TRUE(this->AreEqual(A, A3, 1e-8f));

		auto A4 = la::BatchedMultiply(T1.GetMatrix(0), T2);
		ASSERT_EQ(A.Rows(), A4.Rows());
		ASSERT_EQ(A.Cols(), A4.Cols());
		ASSERT_EQ(A.Matrices(), A4.Matrices());
		ASSERT_TRUE(this->AreEqual(A, A4, 1e-8f));
	}
	{
		la::Cube<double, MemoryDomain> T1(4, 3, 1);
		T1.RandomGaussian();

		la::Cube<double, MemoryDomain> T2(3, 5, 1);
		T2.RandomGaussian();

		auto A = T1.BatchedMultiply(T2);

		auto A2 = T1.GetMatrix(0) * T2.GetMatrix(0);
		ASSERT_EQ(A.Rows(), A2.Rows());
		ASSERT_EQ(A.Cols(), A2.Cols());
		ASSERT_EQ(A.Matrices(), 1);
		ASSERT_TRUE(this->AreEqual(A, A2, 1e-15));

		auto A3 = T1.BatchedMultiply(T2.GetMatrix(0));
		ASSERT_EQ(A.Rows(), A2.Rows());
		ASSERT_EQ(A.Cols(), A2.Cols());
		ASSERT_EQ(A.Matrices(), A3.Matrices());
		ASSERT_TRUE(this->AreEqual(A, A3, 1e-15));

		auto A4 = la::BatchedMultiply(T1.GetMatrix(0), T2);
		ASSERT_EQ(A.Rows(), A4.Rows());
		ASSERT_EQ(A.Cols(), A4.Cols());
		ASSERT_EQ(A.Matrices(), A4.Matrices());
		ASSERT_TRUE(this->AreEqual(A, A4, 1e-15));
	}

	// multiple batches (has to be the same # of matrices as lhs)
	{
		la::Cube<float, MemoryDomain> T1(4, 3, 5);
		T1.RandomGaussian();

		la::Cube<float, MemoryDomain> T2(3, 5, T1.Matrices());
		T2.RandomGaussian();

		auto A = T1.BatchedMultiply(T2);
		ASSERT_EQ(A.Matrices(), T1.Matrices());
		for (std::size_t k = 0; k < T1.Matrices(); ++k)
		{
			const auto A2 = T1.GetMatrix(k) * T2.GetMatrix(k);
			ASSERT_TRUE(this->AreEqual(A.GetMatrix(k), A2, 2.39e-7f));
		}
	}
	{
		la::Cube<double, MemoryDomain> T1(4, 3, 5);
		T1.RandomGaussian();

		la::Cube<double, MemoryDomain> T2(3, 5, T1.Matrices());
		T2.RandomGaussian();

		auto A = T1.BatchedMultiply(T2);
		ASSERT_EQ(A.Matrices(), T1.Matrices());
		for (std::size_t k = 0; k < T1.Matrices(); ++k)
		{
			const auto A2 = T1.GetMatrix(k) * T2.GetMatrix(k);
			ASSERT_TRUE(this->AreEqual(A.GetMatrix(k), A2, 1e-15));
		}
	}
}

TYPED_TEST_P(CubeTests, BatchedDot)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	// single batch
	{
		la::Cube<float, MemoryDomain> T1(4, 3, 1);
		T1.RandomGaussian();

		la::Matrix<float, MemoryDomain> T2(3, 1);
		T2.RandomGaussian();

		auto A = T1.BatchedDot(T2);

		auto A2 = T1.GetMatrix(0) * T2.Column(0);
		ASSERT_EQ(A.Rows(), A2.Size());
		ASSERT_EQ(A.Cols(), 1);
		ASSERT_TRUE(this->AreEqual(A, A2, 1e-8f));

		auto A3 = T1.BatchedDot(T2.Column(0));
		ASSERT_EQ(A.Rows(), A3.Rows());
		ASSERT_EQ(A.Cols(), A3.Cols());
		ASSERT_TRUE(this->AreEqual(A, A3, 1e-8f));

		// no case of a single matrix dot multiple vectors, as that's just gemm
	}
	{
		la::Cube<double, MemoryDomain> T1(4, 3, 1);
		T1.RandomGaussian();

		la::Matrix<double, MemoryDomain> T2(3, 1);
		T2.RandomGaussian();

		auto A = T1.BatchedDot(T2);

		auto A2 = T1.GetMatrix(0) * T2.Column(0);
		ASSERT_EQ(A.Rows(), A2.Size());
		ASSERT_EQ(A.Cols(), 1);
		ASSERT_TRUE(this->AreEqual(A, A2, 1e-15));

		auto A3 = T1.BatchedDot(T2.Column(0));
		ASSERT_EQ(A.Rows(), A3.Rows());
		ASSERT_EQ(A.Cols(), A3.Cols());
		ASSERT_TRUE(this->AreEqual(A, A3, 1e-15));

		// no case of a single matrix dot multiple vectors, as that's just gemm
	}

	// multiple batches (has to be the same # of columns as lhs)
	{
		la::Cube<float, MemoryDomain> T1(4, 3, 5);
		T1.RandomGaussian();

		la::Matrix<float, MemoryDomain> T2(3, T1.Matrices());
		T2.RandomGaussian();

		auto A = T1.BatchedDot(T2);
		ASSERT_EQ(A.Cols(), T1.Matrices());
		for (std::size_t k = 0; k < T1.Matrices(); ++k)
		{
			const auto A2 = T1.GetMatrix(k) * T2.Column(k);
			ASSERT_TRUE(this->AreEqual(A.Column(k), A2, 5.0e-7f));
		}
	}
	{
		la::Cube<double, MemoryDomain> T1(4, 3, 5);
		T1.RandomGaussian();

		la::Matrix<double, MemoryDomain> T2(3, T1.Matrices());
		T2.RandomGaussian();

		auto A = T1.BatchedDot(T2);
		ASSERT_EQ(A.Cols(), T1.Matrices());
		for (std::size_t k = 0; k < T1.Matrices(); ++k)
		{
			const auto A2 = T1.GetMatrix(k) * T2.Column(k);
			ASSERT_TRUE(this->AreEqual(A.Column(k), A2, 1e-15));
		}
	}
}

TYPED_TEST_P(CubeTests, Serialization)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	la::Cube<float, MemoryDomain> v1 = la::RandomGaussian<float, MemoryDomain>(10ul, 21ul, 3ul);
	std::cout << v1 << std::endl;
	v1.ToBinaryFile("c1.npy");

	la::Cube<float, MemoryDomain> v2(15, 4, 3, 0.78f);
	v2.FromBinaryFile("c1.npy");
	std::cout << v2 << std::endl;
	ASSERT_TRUE(this->AreEqual(v1, v2, Traits<float>::tolerance));

	la::Cube<double, MemoryDomain> v3 = la::RandomGaussian<double, MemoryDomain>(10ul, 7ul, 2ul);
	std::cout << v3 << std::endl;
	v3.ToBinaryFile("c3.npz", true);

	la::Cube<double, MemoryDomain> v4(15, 13, 7, 0.78);
	v4.FromBinaryFile("c3.npz", true);
	std::cout << v4 << std::endl;
	ASSERT_TRUE(this->AreEqual(v3, v4, Traits<double>::tolerance));

	la::Cube<int, MemoryDomain> v5 = la::LinSpace<int, MemoryDomain>(1, 100, 10ul, 13ul, 10ul);
	std::cout << v5 << std::endl;
	v5.ToBinaryFile("c5.npy");

	la::Cube<int, MemoryDomain> v6(15, 42, 23);
	v6.FromBinaryFile("c5.npy");
	std::cout << v6 << std::endl;
	ASSERT_TRUE(this->AreEqual(v5, v6, 0));
}

// clang-format off
REGISTER_TYPED_TEST_SUITE_P(CubeTests,
							Allocation,
							Copy,
							BracketOperator,
							Linspace,
							RandomUniform,
							RandomGaussian,
							GetMatrix,
							SetMatrix,
							KroneckerProduct,
							CubeWiseSum,
							BatchedMultiply,
							BatchedDot,
							Serialization
);
// clang-format on
