
#pragma once

#include <gtest/gtest.h>

#include "Dense/Matrix/Matrix.h"
#include "Dense/Solvers/PluSolver.h"
#include "Dense/Solvers/QrSolver.h"
#include "Traits.h"

#include "IgnoreWarning.h"

#include <filesystem>

template<typename DomainT>
class MatrixTests: public ::testing::Test
{
public:
	template<typename T, la::MemoryDomain U>
	static constexpr bool AreEqual(const la::Matrix<T, U>& lhs, const la::Matrix<T, U>& rhs, const T tolerance = Traits<T>::tolerance) noexcept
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
			if (std::abs(_lhs[i] - _rhs[i]) > tolerance)
			{
				std::cout << "i=" << i << " | lhs=" << _lhs[i] << " | rhs=" << _rhs[i] << " | diff=" << std::abs(_lhs[i] - _rhs[i]) << std::endl;
				return false;
			}
		}

		return true;
	}

	template<typename T, la::MemoryDomain U>
	static la::Matrix<T, U> GetInvertibleMatrix(const std::size_t nRows, const unsigned seed = 1234) noexcept
	{
		auto A = la::RandomUniform<T, U>(nRows, nRows, seed);
		auto _A = A.Get();

		for (std::size_t i = 0; i < nRows; ++i)
			_A[i + nRows * i] += 2;

		A.CopyFrom(_A);
		return A;
	}
};

TYPED_TEST_SUITE_P(MatrixTests);

TYPED_TEST_P(MatrixTests, Allocation)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m1(10, 5, 1.2345f);
	la::Matrix<double, MemoryDomain> m2(10, 5, 1.2345);
	la::Matrix<int, MemoryDomain> m3(10, 5, 4);
}

TYPED_TEST_P(MatrixTests, Copy)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m1(10, 5, 1.2345f);
	la::Matrix<float, MemoryDomain> m2(m1);

	ASSERT_TRUE(this->AreEqual(m1, m2));

	la::Matrix<double, MemoryDomain> m3(10, 5, 1.2345);
	la::Matrix<double, MemoryDomain> m4(m3);

	ASSERT_TRUE(this->AreEqual(m3, m4));

	la::Matrix<int, MemoryDomain> m5(10, 5, 10);
	la::Matrix<int, MemoryDomain> m6(m5);

	ASSERT_TRUE(this->AreEqual(m5, m6));
}

TYPED_TEST_P(MatrixTests, BracketOperator)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	if constexpr (la::OnHost<MemoryDomain>())
	{
		la::Matrix<float, MemoryDomain> m1(10, 12, 1.2345f);
		m1[4] = 2.0;

		const auto v2 = m1;
		std::cout << v2[0];

		auto _v = m1.Get();
		ASSERT_FLOAT_EQ(_v[4], 2.0);

		m1(1, 5) = 4;
		std::cout << v2(2, 4);

		_v = m1.Get();
		ASSERT_FLOAT_EQ(_v[1 + 5 * m1.Rows()], 4.0);
	}
}

TYPED_TEST_P(MatrixTests, Eye)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	const auto v = la::Eye<float, MemoryDomain>(128);

	auto _v = v.Get();
	for (std::size_t i = 0; i < v.Rows(); ++i)
		ASSERT_TRUE(std::fabs(_v[i + v.Rows() * i] - 1.0f) <= 5e-16f);
}

TYPED_TEST_P(MatrixTests, Linspace)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> v = la::LinSpace<float, MemoryDomain>(0.0f, 1.0f, 10, 10);

	auto _v = v.Get();
	__START_IGNORING_WARNINGS__
	__IGNORE_WARNING__("-Wnull-dereference")
	ASSERT_TRUE(std::fabs(_v[0] - 0.0f) <= 1e-7f);
	ASSERT_TRUE(std::fabs(_v[_v.size() - 1] - 1.0f) <= 1e-7f);
	__STOP_IGNORING_WARNINGS__
}

TYPED_TEST_P(MatrixTests, RandomUniform)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	const auto v = la::RandomUniform<float, MemoryDomain>(10, 10, 1234);

	auto _v = v.Get();
	for (const auto& iter : _v)
		ASSERT_TRUE(iter >= 0.0f && iter <= 1.0f);
}

TYPED_TEST_P(MatrixTests, RandomGaussian)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> v = la::RandomGaussian<float, MemoryDomain>(10, 10, 1234);
}

TYPED_TEST_P(MatrixTests, GetColumn)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m1(10, 5, 1.2345f);

	for (unsigned j = 0; j < m1.Cols(); ++j)
	{
		auto col = m1.Get(j);

		ASSERT_EQ(static_cast<unsigned>(col.size()), m1.Rows());
		for (std::size_t i = 0; i < col.size(); ++i)
			ASSERT_TRUE(std::fabs(col[i] - 1.2345f) <= 1e-7f);
	}
}

TYPED_TEST_P(MatrixTests, SetColumn)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m1(10, 5, 1.2345f);

	auto _m1 = m1.Get();

	const la::Vector<float, MemoryDomain> v1(10, 2.3456f);

	auto _v1 = v1.Get();
	m1.SetColumn(v1, 3);

	for (unsigned j = 0; j < m1.Cols(); ++j)
	{
		auto col = m1.Get(j);

		ASSERT_EQ(static_cast<unsigned>(col.size()), m1.Rows());

		if (j != 3)
		{
			for (std::size_t i = 0; i < col.size(); ++i)
				ASSERT_TRUE(std::fabs(col[i] - _m1[i + m1.Rows() * j]) <= 1e-7f);
		}
		else
		{
			for (std::size_t i = 0; i < col.size(); ++i)
				ASSERT_TRUE(std::fabs(col[i] - _v1[i]) <= 1e-7f);
		}
	}
}

TYPED_TEST_P(MatrixTests, RandomShuffle)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m = la::RandomGaussian<float, MemoryDomain>(10, 20, 1234);

	auto _m1 = m.Get();

	m.RandomShuffleColumns(2345);
	auto _m2 = m.Get();

	// check columns have been permuted, not changing rows
	for (std::size_t j = 0; j < m.Cols(); ++j)
	{
		std::size_t j2 = 0;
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

		for (std::size_t i = 0; i < m.Rows(); ++i)
			ASSERT_DOUBLE_EQ(_m2[i + j2 * m.Rows()], _m1[i + j * m.Rows()]);
	}
}

TYPED_TEST_P(MatrixTests, RandomShufflePair)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m = la::RandomGaussian<float, MemoryDomain>(10, 20, 1234);
	la::Matrix<float, MemoryDomain> n = la::RandomGaussian<float, MemoryDomain>(15, 20, 1234);

	auto _m1 = m.Get();
	auto _n1 = n.Get();

	la::RandomShuffleColumnsPair<float, MemoryDomain>(m, n, 2345);
	auto _m2 = m.Get();
	auto _n2 = n.Get();

	// check columns have been permuted, not changing rows
	for (std::size_t j = 0; j < m.Cols(); ++j)
	{
		std::size_t j2 = 0;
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

		std::size_t k2 = 0;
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

		for (std::size_t i = 0; i < m.Rows(); ++i)
		{
			ASSERT_DOUBLE_EQ(_m2[i + j2 * m.Rows()], _m1[i + j * m.Rows()]);
			ASSERT_DOUBLE_EQ(_n2[i + j2 * n.Rows()], _n1[i + j * n.Rows()]);
		}
	}
}

TYPED_TEST_P(MatrixTests, SubMatrix)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m = la::RandomGaussian<float, MemoryDomain>(10, 20, 1234);

	const std::size_t nStart = 4;
	const std::size_t nEnd = 17;
	la::Matrix<float, MemoryDomain> n(m, nStart, nEnd);

	ASSERT_EQ(n.Rows(), m.Rows());
	ASSERT_EQ(n.Cols(), nEnd - nStart);

	auto _m = m.Get();
	auto _n = n.Get();

	for (std::size_t i = 0; i < m.Rows(); ++i)
	{
		for (std::size_t j = nStart; j < nEnd; ++j)
		{
			ASSERT_DOUBLE_EQ(_m[i + j * m.Rows()], _n[i + (j - nStart) * n.Rows()]);
		}
	}
}

TYPED_TEST_P(MatrixTests, Scale)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m = la::RandomGaussian<float, MemoryDomain>(10, 20, 1234);
	const auto _m1 = m.Get();
	m *= 2.0f;
	const auto _m2 = m.Get();
	for (std::size_t i = 0; i < _m1.size(); ++i)
		ASSERT_FLOAT_EQ(_m1[i] * 2.0f, _m2[i]);
}

TYPED_TEST_P(MatrixTests, ElementWiseProduct)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m1 = la::RandomGaussian<float, MemoryDomain>(10, 20, 1234);
	la::Matrix<float, MemoryDomain> m2 = la::RandomGaussian<float, MemoryDomain>(10, 20, 1234);
	const auto _m1 = m1.Get();
	const auto _m2 = m2.Get();
	m1.ElementWiseProduct(m2);
	const auto _m3 = m1.Get();
	for (std::size_t i = 0; i < _m1.size(); ++i)
		ASSERT_FLOAT_EQ(_m1[i] * _m2[i], _m3[i]);
}

TYPED_TEST_P(MatrixTests, ScaleColumns)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m = la::RandomUniform<float, MemoryDomain>(10, 100, 1234);
	la::Vector<float, MemoryDomain> v(m.Cols(), 2.0);

	auto _v = v.Get();
	auto _m1 = m.Get();

	m.ScaleColumns(v);
	auto _m2 = m.Get();

	for (std::size_t i = 0; i < m.Rows(); ++i)
	{
		for (std::size_t j = 0; j < m.Cols(); ++j)
			ASSERT_NEAR(_m2[i + j * m.Rows()], _m1[i + j * m.Rows()] * _v[j], 1e-7);
	}
}

// BLAS
TYPED_TEST_P(MatrixTests, Add)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> v1 = la::LinSpace<float, MemoryDomain>(-1.0, 1.0, 100, 20);

	auto _v1 = v1.Get();

	la::Matrix<float, MemoryDomain> v2 = la::RandomUniform<float, MemoryDomain>(v1.Rows(), v1.Cols(), 1234);

	auto _v2 = v2.Get();

	auto v3 = v1 + v2;

	auto _v3 = v3.Get();

	for (std::size_t i = 0; i < v1.Size(); ++i)
		ASSERT_NEAR(_v3[i], _v1[i] + _v2[i], 1e-7f);

	auto v4 = v1.Add(v2, la::MatrixOperation::None, la::MatrixOperation::None, 1.0, 2.0);

	auto _v4 = v4.Get();

	for (std::size_t i = 0; i < v1.Size(); ++i)
		ASSERT_NEAR(_v4[i], _v1[i] + 2.0f * _v2[i], 1.2e-7f);

	la::Vector<int, MemoryDomain> v5(32, 5);

	auto _v5 = v5.Get();

	la::Vector<int, MemoryDomain> v6(32, 7);

	auto _v6 = v6.Get();

	auto v7 = v5.Add(v6, 3);

	auto _v7 = v7.Get();

	for (std::size_t i = 0; i < v7.Size(); ++i)
		ASSERT_EQ(_v7[i], _v5[i] + 3 * _v6[i]);

	auto v8 = v5.Add(v6, -2);

	auto _v8 = v8.Get();

	for (std::size_t i = 0; i < v7.Size(); ++i)
		ASSERT_EQ(_v8[i], _v5[i] - 2 * _v6[i]);

	v5.AddEqual(v6, +10);

	auto _v5New = v5.Get();

	for (std::size_t i = 0; i < v7.Size(); ++i)
		ASSERT_EQ(_v5New[i], _v5[i] + 10 * _v6[i]);
}

TYPED_TEST_P(MatrixTests, AddMatrix)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	if constexpr (MemoryDomain != la::MemoryDomain::Device)
		return;

	la::Matrix<float, MemoryDomain> m1 = la::LinSpace<float, MemoryDomain>(-1.0f, 1.0f, 100, 100);

	auto _m1 = m1.Get();

	la::Matrix<float, MemoryDomain> m2 = la::RandomUniform<float, MemoryDomain>(m1.Rows(), m1.Cols(), 1234);

	auto _m2 = m2.Get();

	auto m3 = m1 + m2;

	auto _m3 = m3.Get();

	for (std::size_t i = 0; i < m1.Size(); ++i)
		ASSERT_NEAR(_m3[i], _m1[i] + _m2[i], 1e-7f);

	auto m4 = m1.Add(m2, la::MatrixOperation::None, la::MatrixOperation::None, 2.0, 3.0);

	auto _m4 = m4.Get();

	for (std::size_t i = 0; i < m1.Size(); ++i)
		ASSERT_NEAR(_m4[i], 2.0f * _m1[i] + 3.0f * _m2[i], 5e-7) << i << "; "
																 << "m4=" << _m4[i] << "; m1=" << _m1[i] << "; m2=" << _m2[i];
}

TYPED_TEST_P(MatrixTests, BroadcastAdd)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m1 = la::LinSpace<float, MemoryDomain>(-1.0f, 1.0f, 64, 128);

	auto _m1 = m1.Get();
	auto m1Copy = m1;

	la::Vector<float, MemoryDomain> v1 = la::RandomUniform<float, MemoryDomain>(m1.Rows());

	auto _v1 = v1.Get();

	la::Vector<float, MemoryDomain> v2 = la::RandomUniform<float, MemoryDomain>(m1.Cols());

	auto _v2 = v2.Get();

	auto m2 = m1.AddEqualBroadcast(v1, false, 2.5f);

	auto _m2 = m2.Get();

	auto m3 = m1Copy.AddEqualBroadcast(v2, true, 5.2f);

	auto _m3 = m3.Get();

	for (std::size_t i = 0; i < m1.Rows(); ++i)
	{
		for (std::size_t j = 0; j < m1.Cols(); ++j)
		{
			ASSERT_NEAR(_m2[i + j * m1.Rows()], _m1[i + j * m1.Rows()] + 2.5f * _v1[i], 5e-7);
			ASSERT_NEAR(_m3[i + j * m1.Rows()], _m1[i + j * m1.Rows()] + 5.2f * _v2[j], 5e-7);
		}
	}
}

TYPED_TEST_P(MatrixTests, Reciprocal)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Vector<float, MemoryDomain> v1 = la::LinSpace<float, MemoryDomain>(1.0, 2.0, 100);

	auto _v1 = v1.Get();

	v1.Reciprocal();
	auto _v2 = v1.Get();

	for (std::size_t i = 0; i < v1.Size(); ++i)
		ASSERT_NEAR(1.0f / _v1[i], _v2[i], 1e-7);
}

TYPED_TEST_P(MatrixTests, Multiply)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m1(10, 10, 1.2345f);

	auto _m1 = m1.Get();

	la::Matrix<float, MemoryDomain> m2(10, 10, 9.8765f);

	auto _m2 = m2.Get();

	auto m3 = m1 * m2;

	auto _m3 = m3.Get();

	for (std::size_t i = 0; i < m1.Rows(); ++i)
	{
		for (std::size_t j = 0; j < m1.Cols(); ++j)
		{
			double m1m2 = 0.0;
			for (std::size_t k = 0; k < m1.Cols(); ++k)
				m1m2 += static_cast<double>(_m1[i + k * m1.Rows()] * _m2[k + j * m2.Rows()]);
			ASSERT_TRUE(std::fabs(static_cast<float>(m1m2) - _m3[i + j * m1.Rows()]) <= 5e-5f);
		}
	}
}

TYPED_TEST_P(MatrixTests, SubMultiply)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m1(10, 10, 1.2345f);

	auto _m1 = m1.Get();

	la::Matrix<float, MemoryDomain> m2(10, 10, 9.8765f);

	auto _m2 = m2.Get();

	la::Matrix<float, MemoryDomain> m3(m1.Rows(), m2.Cols(), -123456789.0f);
	auto _initialM3 = m3.Get();

	la::Matrix<float, MemoryDomain> m4 = m1 * m2;
	auto _m4 = m4.Get();

	const std::size_t rowStartM1 = 2;
	const std::size_t nRowsM1 = 3;

	const std::size_t colStartM1 = 4;
	const std::size_t nColsM1 = 4;

	const std::size_t rowStartM2 = 3;
	const std::size_t colStartM2 = 3;
	const std::size_t nColsM2 = 5;
	m1.SubMultiply(m3, m2, rowStartM1, colStartM1, nRowsM1, nColsM1, colStartM2, nColsM2);

	auto _m3 = m3.Get();

	for (std::size_t i = rowStartM1; i < rowStartM1 + nRowsM1; ++i)
	{
		for (std::size_t j = colStartM2; j < colStartM2 + nColsM2; ++j)
		{
			double m1m2 = 0.0;
			for (std::size_t k = 0; k < nColsM1; ++k)
				m1m2 += static_cast<double>(_m1[i + (k + colStartM1) * m1.Rows()] * _m2[(k + rowStartM2) + j * m2.Rows()]);

			ASSERT_NEAR(m1m2, _m3[i + j * m1.Rows()], 5e-5) << "i=" << i << "; j=" << j << "; idx=" << i + j * m1.Rows();
		}
	}

	for (std::size_t i = 0; i < rowStartM1; ++i)
		for (std::size_t j = 0; j < colStartM2; ++j)
			ASSERT_NEAR(_initialM3[i + j * m1.Rows()], _m3[i + j * m1.Rows()], 5e-5);
	for (std::size_t i = rowStartM1 + nRowsM1; i < m1.Rows(); ++i)
		for (std::size_t j = colStartM2 + nColsM2; j < m1.Cols(); ++j)
			ASSERT_NEAR(_initialM3[i + j * m1.Rows()], _m3[i + j * m1.Rows()], 5e-5);
}

TYPED_TEST_P(MatrixTests, Dot)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> m1(10, 10, 1.2345f);

	auto _m1 = m1.Get();

	la::Vector<float, MemoryDomain> v1(10, 9.8765f);

	auto _v1 = v1.Get();

	auto v2 = m1 * v1;

	auto _v2 = v2.Get();

	for (std::size_t i = 0; i < m1.Rows(); ++i)
	{
		double m1v1 = 0.0;
		for (std::size_t j = 0; j < m1.Cols(); ++j)
			m1v1 += static_cast<double>(_m1[i + j * m1.Rows()] * _v1[j]);
		ASSERT_TRUE(std::fabs(static_cast<float>(m1v1) - _v2[i]) <= 5e-5f);
	}
}

TYPED_TEST_P(MatrixTests, KroneckerProduct)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Vector<float, MemoryDomain> u(64, 0.1f);

	auto _u = u.Get();

	la::Vector<float, MemoryDomain> v(128, 0.2f);

	auto _v = v.Get();

	la::Matrix<float, MemoryDomain> A = la::KroneckerProduct<float, MemoryDomain>(u, v, 2.0);

	auto _A = A.Get();
	ASSERT_EQ(A.Rows(), u.Size());
	ASSERT_EQ(A.Cols(), v.Size());

	for (std::size_t i = 0; i < A.Rows(); ++i)
	{
		for (std::size_t j = 0; j < A.Cols(); ++j)
		{
			float expected = 2.0f * _u[i] * _v[j];
			ASSERT_TRUE(std::fabs(_A[i + A.Rows() * j] - expected) <= 5e-5f);
		}
	}
}

TYPED_TEST_P(MatrixTests, RowWiseSum)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> A(128, 64);
	A.RandomGaussian(1234);

	const auto rowSum = A.RowWiseSum();
	const auto _A = A.Get();
	const auto _rowSum = rowSum.Get();

	ASSERT_EQ(rowSum.Size(), A.Rows());
	for (std::size_t i = 0; i < A.Rows(); ++i)
	{
		double goldenRowSum = 0.0;
		for (std::size_t j = 0; j < A.Cols(); ++j)
			goldenRowSum += static_cast<double>(_A[i + j * A.Rows()]);
		ASSERT_NEAR(goldenRowSum, _rowSum[i], 5e-6);
	}
}

TYPED_TEST_P(MatrixTests, ColumnWiseSum)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> A(128, 64);
	A.RandomGaussian(1234);

	const auto columnSum = A.ColumnWiseSum();
	const auto _A = A.Get();
	const auto _columnSum = columnSum.Get();

	ASSERT_EQ(columnSum.Size(), A.Cols());
	for (std::size_t j = 0; j < A.Cols(); ++j)
	{
		double goldenColSum = 0.0;
		for (std::size_t i = 0; i < A.Rows(); ++i)
			goldenColSum += static_cast<double>(_A[i + j * A.Rows()]);
		ASSERT_NEAR(goldenColSum, _columnSum[j], 5e-6);
	}
}

TYPED_TEST_P(MatrixTests, ColumnWiseAbsoluteMinMax)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> A = la::LinSpace<float, MemoryDomain>(-1.0f, 1.0f, 32, 128);
	auto _A = A.Get();

	auto AMin = A.ColumnWiseArgAbsMinimum();
	auto _AMin = AMin.Get();
	auto AMax = A.ColumnWiseArgAbsMaximum();
	auto _AMax = AMax.Get();

	std::vector<int> _min(A.Cols(), 0);
	std::vector<int> _max(A.Cols(), 0);

	for (std::size_t j = 0; j < A.Cols(); j++)
	{
		for (std::size_t i = 0; i < A.Rows(); i++)
		{
			const std::size_t idx = i + A.Rows() * j;
			if (std::fabs(_A[idx]) < std::fabs(_A[static_cast<std::size_t>(_min[j]) + A.Rows() * j]))
				_min[j] = static_cast<int>(i);
			if (std::fabs(_A[idx]) > std::fabs(_A[static_cast<std::size_t>(_max[j]) + A.Rows() * j]))
				_max[j] = static_cast<int>(i);
		}
	}

	for (std::size_t j = 0; j < A.Cols(); j++)
	{
		ASSERT_TRUE(std::fabs(_min[j] - (_AMin[j] - 1)) <= 1e-7);
		ASSERT_TRUE(std::fabs(_max[j] - (_AMax[j] - 1)) <= 1e-7);
	}
}

TYPED_TEST_P(MatrixTests, TransposeMultiply)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> A(64, 128);
	A.RandomUniform();

	la::Matrix<float, MemoryDomain> B(64, 32);	  // for A^T * B
	B.RandomUniform();

	la::Matrix<float, MemoryDomain> C(16, 128);	   // for A * C^T
	C.RandomUniform();

	la::Matrix<float, MemoryDomain> D(32, 64);	  // for A^T * D^T
	D.RandomUniform();

	auto ATB = A.Multiply(B, la::MatrixOperation::Transpose, la::MatrixOperation::None);
	auto ACT = A.Multiply(C, la::MatrixOperation::None, la::MatrixOperation::Transpose);
	auto ATDT = A.Multiply(D, la::MatrixOperation::Transpose, la::MatrixOperation::Transpose);

	auto _A = A.Get();
	auto _B = B.Get();
	auto _C = C.Get();
	auto _D = D.Get();

	auto _ATB = ATB.Get();
	auto _ACT = ACT.Get();
	auto _ATDT = ATDT.Get();

	for (std::size_t i = 0; i < A.Rows(); ++i)
	{
		for (std::size_t j = 0; j < B.Cols(); ++j)
		{
			double goldenATB = 0.0;
			for (std::size_t k = 0; k < A.Rows(); ++k)
				goldenATB += static_cast<double>(_A[k + i * A.Rows()] * _B[k + j * B.Rows()]);
			ASSERT_NEAR(goldenATB / static_cast<double>(_ATB[i + j * ATB.Rows()]), 1.0, 5e-7);
		}
	}

	for (std::size_t i = 0; i < A.Rows(); ++i)
	{
		for (std::size_t j = 0; j < C.Rows(); ++j)
		{
			double goldenACT = 0.0;
			for (std::size_t k = 0; k < A.Cols(); ++k)
				goldenACT += static_cast<double>(_A[i + k * A.Rows()] * _C[j + k * C.Rows()]);
			ASSERT_NEAR(goldenACT / static_cast<double>(_ACT[i + j * ACT.Rows()]), 1.0, 6e-7);
		}
	}

	for (std::size_t i = 0; i < A.Cols(); ++i)
	{
		for (std::size_t j = 0; j < D.Rows(); ++j)
		{
			double goldenATDT = 0.0;
			for (std::size_t k = 0; k < A.Rows(); ++k)
				goldenATDT += static_cast<double>(_A[k + i * A.Rows()] * _D[j + k * D.Rows()]);
			ASSERT_NEAR(goldenATDT / static_cast<double>(_ATDT[i + j * ATDT.Rows()]), 1.0, 5e-7);
		}
	}
}

TYPED_TEST_P(MatrixTests, Transpose)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> A(3, 4);
	A.LinSpace(0.f, 1.f);
	const auto a = A.Get();

	la::Matrix<float, MemoryDomain> AT = la::Transpose(A);
	ASSERT_EQ(AT.Cols(), A.Rows());
	ASSERT_EQ(AT.Rows(), A.Cols());
	ASSERT_EQ(AT.LeadingDimension(), AT.PaddedRows());
	ASSERT_EQ(A.LeadingDimension(), A.PaddedRows());
	const auto at = AT.Get();
	for (std::size_t i = 0; i < A.Rows(); ++i)
		for (std::size_t j = 0; j < A.Cols(); ++j)
			ASSERT_FLOAT_EQ(a[i + j * A.Rows()], at[j + i * AT.Rows()]);

	la::Matrix<float, MemoryDomain> A2 = la::ZerosLike(A);
	ASSERT_FLOAT_EQ(A2.AbsoluteMaximum(), 0.0);
	la::Transpose(A2, AT);
	ASSERT_EQ(A2.Cols(), A.Cols());
	ASSERT_EQ(A2.Rows(), A.Rows());
	ASSERT_EQ(A2.LeadingDimension(), A2.PaddedRows());
	ASSERT_EQ(A.LeadingDimension(), A.PaddedRows());
	const auto a2 = A2.Get();
	for (std::size_t i = 0; i < A.Rows(); ++i)
		for (std::size_t j = 0; j < A.Cols(); ++j)
			ASSERT_FLOAT_EQ(a[i + j * A.Rows()], a2[i + j * A.Rows()]);

	// double transpose returns the original matrix
	const auto identity = A.Transpose().Transpose();
	ASSERT_EQ(identity.Rows(), A.Rows());
	ASSERT_EQ(identity.Cols(), A.Cols());
	ASSERT_TRUE(this->AreEqual(identity, A));
}

TYPED_TEST_P(MatrixTests, Serialization)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);

	la::Matrix<float, MemoryDomain> v1 = la::RandomGaussian<float, MemoryDomain>(10ul, 21ul);
	std::cout << v1 << std::endl;
	v1.ToBinaryFile("m1.npy");

	la::Matrix<float, MemoryDomain> v2(15, 4, 0.78f);
	v2.FromBinaryFile("m1.npy");
	std::cout << v2 << std::endl;
	ASSERT_TRUE(this->AreEqual(v1, v2));

	la::Matrix<double, MemoryDomain> v3 = la::RandomGaussian<double, MemoryDomain>(10ul, 7ul);
	std::cout << v3 << std::endl;
	v3.ToBinaryFile("m3.npz", true);

	la::Matrix<double, MemoryDomain> v4(15, 13, 0.78);
	v4.FromBinaryFile("m3.npz", true);
	std::cout << v4 << std::endl;
	ASSERT_TRUE(this->AreEqual(v3, v4));

	la::Matrix<int, MemoryDomain> v5 = la::LinSpace<int, MemoryDomain>(1, 100, 10ul, 13ul);
	std::cout << v5 << std::endl;
	v5.ToBinaryFile("m5.npy");

	la::Matrix<int, MemoryDomain> v6(15, 42);
	v6.FromBinaryFile("m5.npy");
	std::cout << v6 << std::endl;
	ASSERT_TRUE(this->AreEqual(v5, v6));
}

// solvers
TYPED_TEST_P(MatrixTests, LuSolver)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	auto A = la::RandomGaussian<float, MemoryDomain>(10, 10, 1234);
	auto _A = A.Get();
	for (std::size_t i = 0; i < A.Rows(); ++i)
		_A[i + i * A.Rows()] += 10.0f;
	A = la::Matrix<float, MemoryDomain>(_A, A.Rows(), A.Cols());

	la::PluSolver<la::Dynamic, float, MemoryDomain> solver(A);
	ASSERT_TRUE(solver.IsValid());

	la::Matrix<float, MemoryDomain> b(10, 3, 1.0);
	const auto _b = b.Get();
	ASSERT_TRUE(solver.Solve(b));

	// verify the matrix hasn't changed
	auto A2 = la::Matrix<float, MemoryDomain>(_A, A.Rows(), A.Cols());
	ASSERT_TRUE(this->AreEqual(A, A2));

	// verify A * x = b
	auto bCheck = A * b;
	auto b2 = la::Matrix<float, MemoryDomain>(_b, b.Rows(), b.Cols());
	ASSERT_TRUE(this->AreEqual(bCheck, b2, 3.58e-7f));
}

TYPED_TEST_P(MatrixTests, LuSolverTestCase)
{
	std::filesystem::path path = testing::UnitTest::GetInstance()->current_test_info()->file();
	const auto filePath = path.parent_path().string() + "/Data/";

	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> A;
	A.FromBinaryFile(filePath + "InvertibleMatrixFloat.npy");

	la::PluSolver<la::Dynamic, float, MemoryDomain> solver(A);
	ASSERT_TRUE(solver.IsValid());

	la::Vector<float, MemoryDomain> b;
	b.FromBinaryFile(filePath + "OnesFloat.npy");
	la::Matrix<float, MemoryDomain> sol(b.Size(), 1);
	ASSERT_TRUE(solver.Solve(sol, b.AsMatrix()));
	const auto _sol = sol.Get();

	for (const auto& x : _sol)
		EXPECT_NEAR(x, 1.0, 2.4e-6);
}

TYPED_TEST_P(MatrixTests, LuSolverTestCaseBigger)
{
	std::filesystem::path path = testing::UnitTest::GetInstance()->current_test_info()->file();
	const auto filePath = path.parent_path().string() + "/Data/";

	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> A;
	A.FromBinaryFile(filePath + "InvertibleMatrixFloatBigger.npy");

	la::PluSolver<la::Dynamic, float, MemoryDomain> solver(A);
	ASSERT_TRUE(solver.IsValid());

	la::Vector<float, MemoryDomain> b;
	b.FromBinaryFile(filePath + "OnesFloatBigger.npy");
	la::Matrix<float, MemoryDomain> sol(b.Size(), 1);
	ASSERT_TRUE(solver.Solve(sol, b.AsMatrix()));
	const auto _sol = sol.Get();

	for (const auto& x : _sol)
		EXPECT_NEAR(x, 1.0, 9e-5);
}

TYPED_TEST_P(MatrixTests, QrSolver)
{
	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	auto A = la::RandomGaussian<float, MemoryDomain>(10, 10, 1234);
	auto _A = A.Get();
	for (std::size_t i = 0; i < A.Rows(); ++i)
		_A[i + i * A.Rows()] += 10.0f;
	A = la::Matrix<float, MemoryDomain>(_A, A.Rows(), A.Cols());

	la::QrSolver<la::Dynamic, float, MemoryDomain> solver(A);
	ASSERT_TRUE(solver.IsValid());

	la::Matrix<float, MemoryDomain> b(10, 3, 1.0);
	const auto _b = b.Get();
	ASSERT_TRUE(solver.Solve(b));

	// verify the matrix hasn't changed
	auto A2 = la::Matrix<float, MemoryDomain>(_A, A.Rows(), A.Cols());
	ASSERT_TRUE(this->AreEqual(A, A2));

	// verify A * x = b
	auto bCheck = A * b;
	auto b2 = la::Matrix<float, MemoryDomain>(_b, b.Rows(), b.Cols());
	ASSERT_TRUE(this->AreEqual(bCheck, b2, 2e-6f));
}

TYPED_TEST_P(MatrixTests, QrSolverTestCase)
{
	std::filesystem::path path = testing::UnitTest::GetInstance()->current_test_info()->file();
	const auto filePath = path.parent_path().string() + "/Data/";

	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> A;
	A.FromBinaryFile(filePath + "InvertibleMatrixFloat.npy");

	la::QrSolver<la::Dynamic, float, MemoryDomain> solver(A);
	ASSERT_TRUE(solver.IsValid());

	la::Vector<float, MemoryDomain> b;
	b.FromBinaryFile(filePath + "OnesFloat.npy");
	la::Matrix<float, MemoryDomain> sol(b.Size(), 1);
	ASSERT_TRUE(solver.Solve(sol, b.AsMatrix()));
	const auto _sol = sol.Get();

	for (const auto& x : _sol)
		EXPECT_NEAR(x, 1.0, 1.7e-6);
}

TYPED_TEST_P(MatrixTests, QrSolverTestCaseBigger)
{
	std::filesystem::path path = testing::UnitTest::GetInstance()->current_test_info()->file();
	const auto filePath = path.parent_path().string() + "/Data/";

	static constexpr auto MemoryDomain = static_cast<la::MemoryDomain>(TypeParam::value);
	la::Matrix<float, MemoryDomain> A;
	A.FromBinaryFile(filePath + "InvertibleMatrixFloatBigger.npy");

	la::QrSolver<la::Dynamic, float, MemoryDomain> solver(A);
	ASSERT_TRUE(solver.IsValid());

	la::Vector<float, MemoryDomain> b;
	b.FromBinaryFile(filePath + "OnesFloatBigger.npy");
	la::Matrix<float, MemoryDomain> sol(b.Size(), 1);
	ASSERT_TRUE(solver.Solve(sol, b.AsMatrix()));
	const auto _sol = sol.Get();

	for (const auto& x : _sol)
		EXPECT_NEAR(x, 1.0, 1.7e-5);
}

// clang-format off
REGISTER_TYPED_TEST_SUITE_P(MatrixTests,
							Allocation,
							Copy,
							BracketOperator,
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
							ElementWiseProduct,
							AddMatrix,
							BroadcastAdd,
							ColumnWiseAbsoluteMinMax,
							ColumnWiseSum,
							Dot,
							KroneckerProduct,
							Multiply,
							Reciprocal,
							RowWiseSum,
							ScaleColumns,
							Add,
							SubMultiply,
							TransposeMultiply,
                            Transpose,
							Serialization,
							LuSolver,
							LuSolverTestCase,
							LuSolverTestCaseBigger,
							QrSolver,
							QrSolverTestCase,
							QrSolverTestCaseBigger
);
// clang-format on
