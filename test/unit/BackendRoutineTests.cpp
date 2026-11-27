#include "LinearAlgebra.h"
#include "Routines/Routines.h"

#include "IgnoreWarning.h"
__START_IGNORING_WARNINGS__
#include <gtest/gtest.h>
__STOP_IGNORING_WARNINGS__

#include <cmath>
#include <cstddef>

namespace
{
	constexpr la::Provider HostProvider() noexcept
	{
#if defined(LA_USE_MKL)
		return la::Provider::Mkl;
#elif defined(LA_USE_OPENBLAS)
		return la::Provider::OpenBlas;
#elif defined(LA_USE_AOCL)
		return la::Provider::Aocl;
#else
		return la::Provider::BlasLapack;
#endif
	}

	constexpr double Tol = 1e-10;
}	 // namespace

// ----------------------------------------------------------------------------
// Backend/Blas/Level1.h
// ----------------------------------------------------------------------------

TEST(BackendRoutineTests, CblasDot)
{
	constexpr auto P = HostProvider();
	la::Vector<double, P> x(4);
	la::Vector<double, P> y(4);
	for (std::size_t i = 0; i < 4; ++i)
	{
		x[i] = static_cast<double>(i + 1);
		y[i] = 2.0;
	}
	EXPECT_NEAR(la::host::cblas::Dot(x, y), 20.0, Tol);
}

TEST(BackendRoutineTests, CblasEuclideanNorm)
{
	constexpr auto P = HostProvider();
	la::Vector<double, P> x(2);
	x[0] = 3.0;
	x[1] = 4.0;
	EXPECT_NEAR(la::host::cblas::EuclideanNorm(x), 5.0, Tol);
}

TEST(BackendRoutineTests, CblasAbsoluteSum)
{
	constexpr auto P = HostProvider();
	la::Vector<double, P> x(3);
	x[0] = -1.0;
	x[1] = 2.5;
	x[2] = -3.5;
	EXPECT_NEAR(la::host::cblas::AbsoluteSum(x), 7.0, Tol);
}

TEST(BackendRoutineTests, CblasScaledMultiplyAddEqual)
{
	constexpr auto P = HostProvider();
	la::Vector<double, P> x(3);
	la::Vector<double, P> y(3);
	x.Fill(1.0);
	y.Fill(2.0);
	la::host::cblas::ScaledMultiplyAddEqual(x, y, 3.0);
	for (std::size_t i = 0; i < 3; ++i)
		EXPECT_NEAR(x[i], 7.0, Tol);
}

TEST(BackendRoutineTests, CblasScale)
{
	constexpr auto P = HostProvider();
	la::Vector<double, P> x(3);
	x[0] = 1.0;
	x[1] = 2.0;
	x[2] = 3.0;
	la::host::cblas::Scale(x, 4.0);
	EXPECT_NEAR(x[0], 4.0, Tol);
	EXPECT_NEAR(x[2], 12.0, Tol);
}

// ----------------------------------------------------------------------------
// Backend/Blas/Level2.h
// ----------------------------------------------------------------------------

TEST(BackendRoutineTests, CblasGemvNoOpAndTranspose)
{
	constexpr auto P = HostProvider();
	la::Matrix<double, P> A(2, 3);
	A(0, 0) = 1.0; A(0, 1) = 2.0; A(0, 2) = 3.0;
	A(1, 0) = 4.0; A(1, 1) = 5.0; A(1, 2) = 6.0;

	la::Vector<double, P> x(3);
	x.Fill(1.0);
	la::Vector<double, P> y(2);
	y.Fill(0.0);
	la::host::cblas::Dot(y, A, x, 1.0, 0.0);
	EXPECT_NEAR(y[0], 6.0, Tol);
	EXPECT_NEAR(y[1], 15.0, Tol);

	la::Vector<double, P> yt(3);
	yt.Fill(0.0);
	la::Vector<double, P> xt(2);
	xt.Fill(1.0);
	la::host::cblas::Dot<la::MatrixOperation::Transpose>(yt, A, xt, 1.0, 0.0);
	EXPECT_NEAR(yt[0], 5.0, Tol);
	EXPECT_NEAR(yt[2], 9.0, Tol);
}

TEST(BackendRoutineTests, CblasGemvNonInnerContiguous)
{
	constexpr auto P = HostProvider();
	la::Matrix<double, P> base(4, 2);
	base.Fill(0.0);
	base(0, 0) = 1.0; base(0, 1) = 2.0;
	base(2, 0) = 3.0; base(2, 1) = 4.0;

	// RowStride == 2 (!IsInnerContiguous) triggers kernel::Dot fallback
	la::DenseMatrixView<double, P, la::MatrixLayout::ColumnMajor, la::Dynamic, la::Dynamic, la::Dynamic, la::Dynamic> nonContig(
		base.Data(), 2, 2, 2, base.LeadingDimension());
	la::Vector<double, P> x(2);
	x[0] = 1.0;
	x[1] = 10.0;
	la::Vector<double, P> y(2);
	y.Fill(0.0);

	la::host::cblas::Dot(y, nonContig, x, 1.0, 0.0);
	EXPECT_NEAR(y[0], 21.0, Tol);
	EXPECT_NEAR(y[1], 43.0, Tol);
}

// ----------------------------------------------------------------------------
// Backend/Blas/Level3.h
// ----------------------------------------------------------------------------

TEST(BackendRoutineTests, CblasMultiplyAndEmpty)
{
	constexpr auto P = HostProvider();
	la::Matrix<double, P> A(2, 3);
	la::Matrix<double, P> B(3, 2);
	la::Matrix<double, P> C(2, 2);
	A.Fill(1.0);
	B.Fill(2.0);
	C.Fill(0.0);
	la::host::cblas::Multiply(C, A, B);
	EXPECT_NEAR(C(0, 0), 6.0, Tol);

	// Empty matrix early return (m == 0)
	la::Matrix<double, P> emptyA(0, 3);
	la::Matrix<double, P> emptyC(0, 2);
	la::host::cblas::Multiply(emptyC, emptyA, B);
}

// ----------------------------------------------------------------------------
// Routines/Host/{Dense,Sparse}/Blas/
// ----------------------------------------------------------------------------

TEST(BackendRoutineTests, RoutinesSubMultiply)
{
	constexpr auto P = HostProvider();
	la::Matrix<double, P> A(3, 3);
	la::Matrix<double, P> B(3, 3);
	la::Matrix<double, P> C(3, 3);
	A.Fill(0.0);
	B.Fill(1.0);
	C.Fill(2.0);

	B.SubMultiply(A, C, 2, 2, 2, la::MatrixOperation::None, la::MatrixOperation::None, 1.0, 0.0);
	EXPECT_NEAR(A(0, 0), 4.0, Tol);
	EXPECT_NEAR(A(1, 1), 4.0, Tol);
	EXPECT_NEAR(A(2, 2), 0.0, Tol);

	la::Matrix<float, P> Af(3, 3);
	la::Matrix<float, P> Bf(3, 3);
	la::Matrix<float, P> Cf(3, 3);
	Af.Fill(0.0f);
	Bf.Fill(1.0f);
	Cf.Fill(2.0f);
	Bf.SubMultiply(Af, Cf, 2, 2, 2, la::MatrixOperation::None, la::MatrixOperation::None, 1.0f, 0.0f);
	EXPECT_NEAR(Af(0, 0), 4.0f, 1e-5f);

	la::Vector<double, P> xd(4);
	la::Vector<double, P> yd(4);
	xd.Fill(1.0);
	yd.Fill(2.0);
	la::ScaledMultiplyAddEqual(xd, yd, 3.0);
	EXPECT_NEAR(xd[0], 7.0, Tol);
	la::Scale(xd, 0.5);
	EXPECT_NEAR(xd[0], 3.5, Tol);

	la::Vector<int, P> xi(4);
	la::Vector<int, P> yi(4);
	xi.Fill(1);
	yi.Fill(2);
	la::ScaledMultiplyAddEqual(xi, yi, 3);
	EXPECT_EQ(xi[0], 7);
}

// ----------------------------------------------------------------------------
// Backend/Lapack/Lapack.h
// ----------------------------------------------------------------------------

TEST(BackendRoutineTests, LapackePluFactorAndSolve)
{
	constexpr auto P = HostProvider();
	la::Matrix<double, P> A(3, 3);
	A(0, 0) = 4.0; A(0, 1) = 1.0; A(0, 2) = 0.0;
	A(1, 0) = 1.0; A(1, 1) = 4.0; A(1, 2) = 1.0;
	A(2, 0) = 0.0; A(2, 1) = 1.0; A(2, 2) = 4.0;
	const auto ACopy = A;

	la::Vector<int, P> piv(3);
	ASSERT_TRUE(la::host::lapacke::plu::Factor(A, piv));

	la::Matrix<double, P> B(3, 1);
	B.Fill(1.0);
	ASSERT_TRUE(la::host::lapacke::plu::Solve(B, A, piv));

	la::Matrix<double, P> Check(3, 1);
	la::host::cblas::Multiply(Check, ACopy, B);
	for (std::size_t r = 0; r < 3; ++r)
		EXPECT_NEAR(Check(r, 0), 1.0, Tol);
}

TEST(BackendRoutineTests, LapackeCholeskyFactorAndSolve)
{
	constexpr auto P = HostProvider();
	la::Matrix<double, P> A(3, 3);
	A(0, 0) = 4.0; A(0, 1) = 1.0; A(0, 2) = 0.0;
	A(1, 0) = 1.0; A(1, 1) = 4.0; A(1, 2) = 1.0;
	A(2, 0) = 0.0; A(2, 1) = 1.0; A(2, 2) = 4.0;
	const auto ACopy = A;

	ASSERT_TRUE(la::host::lapacke::chol::Factor(A));
	la::Matrix<double, P> B(3, 1);
	B.Fill(1.0);
	ASSERT_TRUE(la::host::lapacke::chol::Solve(B, A));

	la::Matrix<double, P> Check(3, 1);
	la::host::cblas::Multiply(Check, ACopy, B);
	for (std::size_t r = 0; r < 3; ++r)
		EXPECT_NEAR(Check(r, 0), 1.0, Tol);
}

TEST(BackendRoutineTests, LapackeQrFactorAndSolve)
{
	constexpr auto P = HostProvider();
	la::Matrix<double, P> A(3, 3);
	A(0, 0) = 4.0; A(0, 1) = 1.0; A(0, 2) = 0.0;
	A(1, 0) = 1.0; A(1, 1) = 4.0; A(1, 2) = 1.0;
	A(2, 0) = 0.0; A(2, 1) = 1.0; A(2, 2) = 4.0;
	const auto ACopy = A;

	la::Vector<double, P> tau(3);
	ASSERT_TRUE(la::host::lapacke::qr::Factor(A, tau));
	la::Matrix<double, P> B(3, 1);
	B.Fill(1.0);
	ASSERT_TRUE(la::host::lapacke::qr::Solve(B, A, tau));

	la::Matrix<double, P> Check(3, 1);
	la::host::cblas::Multiply(Check, ACopy, B);
	for (std::size_t r = 0; r < 3; ++r)
		EXPECT_NEAR(Check(r, 0), 1.0, Tol);
}

TEST(BackendRoutineTests, LapackeSvdFactorAndSolve)
{
	constexpr auto P = HostProvider();
	la::Matrix<double, P> A(3, 3);
	A(0, 0) = 4.0; A(0, 1) = 1.0; A(0, 2) = 0.0;
	A(1, 0) = 1.0; A(1, 1) = 4.0; A(1, 2) = 1.0;
	A(2, 0) = 0.0; A(2, 1) = 1.0; A(2, 2) = 4.0;
	const auto ACopy = A;

	la::Vector<double, P> sigma(3);
	la::Matrix<double, P> U(3, 3);
	la::Matrix<double, P> VT(3, 3);
	ASSERT_TRUE(la::host::lapacke::svd::Factor(A, sigma, U, VT));

	la::Matrix<double, P> B(3, 1);
	B.Fill(1.0);
	ASSERT_TRUE(la::host::lapacke::svd::Solve(B, sigma, U, VT));

	la::Matrix<double, P> Check(3, 1);
	la::host::cblas::Multiply(Check, ACopy, B);
	for (std::size_t r = 0; r < 3; ++r)
		EXPECT_NEAR(Check(r, 0), 1.0, Tol);
}
