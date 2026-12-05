#include "LinearAlgebra.h"
#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Routines/Host/Kernels/Dense/Blas/Level2.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level2.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level3.h"
#include "Routines/Host/Kernels/Dense/Lapack/Lapack.h"
#include "Routines/Host/Kernels/Sparse/Lapack/ThomasTridiagonalSolver.h"
#include "Routines/Host/Kernels/Transpose.h"

#include "IgnoreWarning.h"
__START_IGNORING_WARNINGS__
#include <gtest/gtest.h>
__STOP_IGNORING_WARNINGS__

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace
{
	constexpr la::MemoryDomain HostDomain() noexcept
	{
#if defined(LA_USE_MKL)
		return la::MemoryDomain::Host;
#elif defined(LA_USE_OPENBLAS)
		return la::MemoryDomain::Host;
#elif defined(LA_USE_AOCL)
		return la::MemoryDomain::Host;
#else
		return la::MemoryDomain::Host;
#endif
	}

	template<typename RealT>
	constexpr RealT Tol() noexcept
	{
		if constexpr (std::is_same_v<RealT, float>)
			return RealT { 1e-4f };
		else
			return RealT { 1e-10 };
	}

	template<typename RealT>
	la::Matrix<RealT, HostDomain()> MakeDiagonallyDominant(const std::size_t n)
	{
		la::Matrix<RealT, HostDomain()> A(n, n);
		for (std::size_t c = 0; c < n; ++c)
		{
			for (std::size_t r = 0; r < n; ++r)
				A(r, c) = (r == c) ? static_cast<RealT>(n + 10) : static_cast<RealT>((r + c) % 3) * RealT { 0.05 };
		}
		return A;
	}

	template<typename RealT>
	la::Matrix<RealT, HostDomain()> MakeSpd(const std::size_t n)
	{
		la::Matrix<RealT, HostDomain()> A(n, n);
		for (std::size_t c = 0; c < n; ++c)
		{
			for (std::size_t r = 0; r < n; ++r)
			{
				const RealT off = RealT { 0.02 } / static_cast<RealT>(1 + (r > c ? r - c : c - r));
				A(r, c) = (r == c) ? static_cast<RealT>(n + 5) : off;
			}
		}
		return A;
	}
}	 // namespace

// ----------------------------------------------------------------------------
// Kernels/Host/Blas/Level1.h
// ----------------------------------------------------------------------------

TEST(KernelTests, Level1Dot)
{
	namespace k = la::host::kernel;

	// Small count (< 4 * lanes) to cover tail & small path
	const float xf[3] = { 1.0f, 2.0f, 3.0f };
	const float yf[3] = { 4.0f, -5.0f, 6.0f };
	EXPECT_NEAR(k::Dot(xf, yf, 3), 12.0f, Tol<float>());

	// Strided incX > 1
	const double xd[6] = { 1.0, 100.0, 2.0, 100.0, 3.0, 100.0 };
	const double yd[6] = { 4.0, 200.0, 5.0, 200.0, 6.0, 200.0 };
	EXPECT_NEAR(k::Dot(xd, yd, 3), 1.0 * 4.0 + 100.0 * 200.0 + 2.0 * 5.0, Tol<double>());
	EXPECT_NEAR(k::Dot(xd, 2, yd, 2, 3), 32.0, Tol<double>());
}

TEST(KernelTests, Level1EuclideanNormSquared)
{
	namespace k = la::host::kernel;

	const float x[6] = { 3.0f, 99.0f, 4.0f, 99.0f, 12.0f, 99.0f };
	EXPECT_NEAR(k::EuclideanNormSquared(x, 3), 3.0f * 3.0f + 99.0f * 99.0f + 4.0f * 4.0f, Tol<float>());
	EXPECT_NEAR(k::EuclideanNormSquared(x, 3, 2), 169.0f, Tol<float>());
}

TEST(KernelTests, Level1EuclideanNorm)
{
	namespace k = la::host::kernel;

	const double x[6] = { 3.0, 99.0, 4.0, 99.0, 0.0, 99.0 };
	EXPECT_NEAR(k::EuclideanNorm(x, 1), 3.0, Tol<double>());
	EXPECT_NEAR(k::EuclideanNorm(x, 3, 2), 5.0, Tol<double>());
}

TEST(KernelTests, Level1AbsoluteSum)
{
	namespace k = la::host::kernel;

	const double x[6] = { -1.5, 99.0, 2.5, 99.0, -3.0, 99.0 };
	EXPECT_NEAR(k::AbsoluteSum(x, 3), 103.0, Tol<double>());
	EXPECT_NEAR(k::AbsoluteSum(x, 3, 2), 7.0, Tol<double>());
}

TEST(KernelTests, Level1Swap)
{
	namespace k = la::host::kernel;

	double x[4] = { 1.0, 2.0, 3.0, 4.0 };
	double y[4] = { 10.0, 20.0, 30.0, 40.0 };
	k::Swap(x, y, 4);
	EXPECT_DOUBLE_EQ(x[0], 10.0);
	EXPECT_DOUBLE_EQ(y[3], 4.0);
	k::Swap(x, y, 2, 2, 2);
	EXPECT_DOUBLE_EQ(x[0], 1.0);
	EXPECT_DOUBLE_EQ(x[2], 3.0);
}

TEST(KernelTests, Level1Copy)
{
	namespace k = la::host::kernel;

	const float src[6] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f };
	float dst[6] = {};
	k::Copy(dst, src, 6);
	for (std::size_t i = 0; i < 6; ++i)
		EXPECT_FLOAT_EQ(dst[i], src[i]);

	float strided[6] = {};
	k::Copy(strided, src, 3, 2, 2);
	EXPECT_FLOAT_EQ(strided[0], 1.0f);
	EXPECT_FLOAT_EQ(strided[2], 3.0f);
	EXPECT_FLOAT_EQ(strided[4], 5.0f);
}

TEST(KernelTests, Level1ScaledMultiplyAdd)
{
	namespace k = la::host::kernel;

	float x[5] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
	const float y[5] = { 2.0f, 2.0f, 2.0f, 2.0f, 2.0f };
	k::ScaledMultiplyAdd(x, y, 3.0f, 2.0f, 5);
	for (std::size_t i = 0; i < 5; ++i)
		EXPECT_FLOAT_EQ(x[i], 2.0f * static_cast<float>(i + 1) + 6.0f);

	double xd[4] = { 1.0, 0.0, 2.0, 0.0 };
	const double yd[4] = { 5.0, 0.0, 6.0, 0.0 };
	k::ScaledMultiplyAdd(xd, yd, 2.0, 0.5, 2, 2, 2);
	EXPECT_DOUBLE_EQ(xd[0], 10.5);
	EXPECT_DOUBLE_EQ(xd[2], 13.0);
}

TEST(KernelTests, Level1ScaledMultiplyAddEqual)
{
	namespace k = la::host::kernel;

	float x[5] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
	const float y[5] = { 10.0f, 10.0f, 10.0f, 10.0f, 10.0f };
	k::ScaledMultiplyAddEqual(x, y, 2.0f, 5);
	for (std::size_t i = 0; i < 5; ++i)
		EXPECT_FLOAT_EQ(x[i], static_cast<float>(i + 1) + 20.0f);

	double xdAll[5] = { 1.0, 2.0, 3.0, 4.0, 5.0 };
	const double ydAll[5] = { 1.0, 1.0, 1.0, 1.0, 1.0 };
	k::ScaledMultiplyAddEqual(xdAll, ydAll, 2.0, 5);
	EXPECT_DOUBLE_EQ(xdAll[4], 7.0);

	double xd[4] = { 1.0, 0.0, 2.0, 0.0 };
	const double yd[4] = { 3.0, 0.0, 4.0, 0.0 };
	k::ScaledMultiplyAddEqual(xd, yd, 2.0, 2, 2, 2);
	EXPECT_DOUBLE_EQ(xd[0], 7.0);
	EXPECT_DOUBLE_EQ(xd[2], 10.0);

	int xi[4] = { 1, 2, 3, 4 };
	const int yi[4] = { 10, 20, 30, 40 };
	k::ScaledMultiplyAddEqual(xi, yi, 2, 4);
	EXPECT_EQ(xi[3], 84);
}

TEST(KernelTests, Level1Scale)
{
	namespace k = la::host::kernel;

	// Sub-lane
	float xSmall[3] = { 1.0f, 2.0f, 3.0f };
	k::Scale(xSmall, 2.0f, 3);
	EXPECT_FLOAT_EQ(xSmall[2], 6.0f);

	// lanes <= count < 4 * lanes (10 floats covers AVX2 8-wide + 2 tail)
	float xMed[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
	k::Scale(xMed, 3.0f, 10);
	EXPECT_FLOAT_EQ(xMed[0], 3.0f);
	EXPECT_FLOAT_EQ(xMed[9], 30.0f);

	// Strided
	double xStr[4] = { 2.0, 99.0, 4.0, 99.0 };
	k::Scale(xStr, 0.5, 2, 2);
	EXPECT_DOUBLE_EQ(xStr[0], 1.0);
	EXPECT_DOUBLE_EQ(xStr[2], 2.0);
}

TEST(KernelTests, Level1GivensRotation)
{
	namespace k = la::host::kernel;

	double c = 0.0;
	double s = 0.0;
	k::GivensRotation(3.0, 0.0, c, s);
	EXPECT_DOUBLE_EQ(c, 1.0);
	EXPECT_DOUBLE_EQ(s, 0.0);

	k::GivensRotation(3.0, 4.0, c, s);
	EXPECT_NEAR(c, 0.6, Tol<double>());
	EXPECT_NEAR(s, -0.8, Tol<double>());

	double x = 3.0;
	double y = 4.0;
	k::ApplyGivensRotation(x, y, c, s);
	EXPECT_NEAR(x, 5.0, Tol<double>());
	EXPECT_NEAR(y, 0.0, Tol<double>());

	double vx[5] = { 3, 3, 3, 3, 3 };
	double vy[5] = { 4, 4, 4, 4, 4 };
	k::ApplyGivensRotation(vx, vy, c, s, 5);
	EXPECT_NEAR(vx[4], 5.0, Tol<double>());
	EXPECT_NEAR(vy[4], 0.0, Tol<double>());

	double sx[4] = { 3, 0, 3, 0 };
	double sy[4] = { 4, 0, 4, 0 };
	k::ApplyGivensRotation(sx, sy, c, s, 2, 2, 2);
	EXPECT_NEAR(sx[2], 5.0, Tol<double>());
	EXPECT_NEAR(sy[2], 0.0, Tol<double>());
}

// ----------------------------------------------------------------------------
// Kernels/Host/Blas/BlasExtensions.h
// ----------------------------------------------------------------------------

TEST(KernelTests, ExtensionsHadamardProduct)
{
	namespace k = la::host::kernel;

	const double a[5] = { 1.0, -4.0, 2.0, 8.0, -0.5 };
	const double b[5] = { 2.0, 2.0, 4.0, 2.0, 0.5 };
	double out[5] = {};

	k::HadamardProduct(out, a, b, 5);
	EXPECT_DOUBLE_EQ(out[0], 2.0);
	EXPECT_DOUBLE_EQ(out[1], -8.0);
	k::HadamardProduct(out, b, 0.5, 5);
	EXPECT_DOUBLE_EQ(out[0], 2.0);

	// Unrolled (>= 4 * lanes) paths for HadamardProduct (out-of-place & in-place)
	double bigA[32] {};
	double bigB[32] {};
	double bigOut[32] {};
	k::Fill(bigA, 2.0, 32);
	k::Fill(bigB, 3.0, 32);
	k::HadamardProduct(bigOut, bigA, bigB, 32);
	EXPECT_DOUBLE_EQ(bigOut[31], 6.0);
	k::HadamardProduct(bigOut, bigB, 0.5, 32);
	EXPECT_DOUBLE_EQ(bigOut[31], 9.0);
}

TEST(KernelTests, ExtensionsZeroAndFill)
{
	namespace k = la::host::kernel;

	double out[5] = { 1.0, 2.0, 3.0, 4.0, 5.0 };
	k::Zero(out, 5);
	EXPECT_DOUBLE_EQ(out[0], 0.0);
	k::Fill(out, 3.0, 5);
	EXPECT_DOUBLE_EQ(out[4], 3.0);

	double bigBuf[32] {};
	k::Fill(bigBuf, 2.5, 32);
	EXPECT_DOUBLE_EQ(bigBuf[31], 2.5);
}

TEST(KernelTests, ExtensionsReductions)
{
	namespace k = la::host::kernel;

	const double a[5] = { 1.0, -4.0, 2.0, 8.0, -0.5 };
	EXPECT_DOUBLE_EQ(k::Sum(a, 5), 6.5);
	EXPECT_DOUBLE_EQ(k::Minimum(a, 5), -4.0);
	EXPECT_DOUBLE_EQ(k::Maximum(a, 5), 8.0);
	EXPECT_DOUBLE_EQ(k::AbsoluteMinimum(a, 5), 0.5);
	EXPECT_DOUBLE_EQ(k::AbsoluteMaximum(a, 5), 8.0);
	EXPECT_EQ(k::AbsoluteMinimumIndex(a, 5), 4);
	EXPECT_EQ(k::AbsoluteMaximumIndex(a, 5), 3);
}

// ----------------------------------------------------------------------------
// Kernels/Host/Blas/Level2.h
// ----------------------------------------------------------------------------

TEST(KernelTests, Level2DotSmallAndStrided)
{
	constexpr auto P = HostDomain();
	la::Matrix<double, P> A(5, 3);
	la::Vector<double, P> x(3);
	la::Vector<double, P> y(5);
	for (std::size_t r = 0; r < 5; ++r)
	{
		y[r] = 1.0;
		for (std::size_t c = 0; c < 3; ++c)
			A(r, c) = static_cast<double>(r + c + 1);
	}
	for (std::size_t c = 0; c < 3; ++c)
		x[c] = 1.0;

	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::NoOp>(y.Data(), A.Data(), x.Data(), A.Rows(), A.Cols(), A.RowStride(), A.ColStride(), 2.0, 0.5,
																					y.Stride(), x.Stride());
	EXPECT_NEAR(y[0], 2.0 * (1 + 2 + 3) + 0.5, Tol<double>());

	la::Vector<double, P> yt(3);
	yt.Fill(1.0);
	la::Vector<double, P> xt(5);
	xt.Fill(1.0);
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::Transpose>(yt.Data(), A.Data(), xt.Data(), A.Rows(), A.Cols(), A.RowStride(), A.ColStride(), 1.0, 0.0,
																						 yt.Stride(), xt.Stride());
	EXPECT_NEAR(yt[0], 1.0 + 2.0 + 3.0 + 4.0 + 5.0, Tol<double>());
}

TEST(KernelTests, Level2DotLargeBlockedAndPrefetch)
{
	constexpr auto P = HostDomain();
	// count >= 512 and runLength >= 8 * lanes (non-multiples to cover tail paths),
	// plus count * ld * sizeof(double) > 524288 to exercise prefetch
	constexpr std::size_t rows = 135;
	constexpr std::size_t cols = 515;
	la::Matrix<double, P> A(rows, cols);
	la::Vector<double, P> x(cols);
	la::Vector<double, P> y(rows);
	A.Fill(1.0);
	x.Fill(1.0);

	// beta == 0
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::NoOp>(y.Data(), A.Data(), x.Data(), A.Rows(), A.Cols(), A.RowStride(), A.ColStride(), 1.0, 0.0);
	EXPECT_NEAR(y[0], static_cast<double>(cols), Tol<double>());
	EXPECT_NEAR(y[rows - 1], static_cast<double>(cols), Tol<double>());

	// beta != 0 && beta != 1
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::NoOp>(y.Data(), A.Data(), x.Data(), A.Rows(), A.Cols(), A.RowStride(), A.ColStride(), 1.0, 0.5);
	EXPECT_NEAR(y[0], 1.5 * static_cast<double>(cols), Tol<double>());

	// GemvAxpyTile prefetch path: count < 512 and count * ld * sizeof(double) > 524288
	la::Matrix<double, P> Apf(160, 500);
	la::Vector<double, P> xpf(500);
	la::Vector<double, P> ypf(160);
	Apf.Fill(1.0);
	xpf.Fill(1.0);
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::NoOp>(ypf.Data(), Apf.Data(), xpf.Data(), Apf.Rows(), Apf.Cols(), Apf.RowStride(), Apf.ColStride(),
																					1.0, 0.0);
	EXPECT_NEAR(ypf[0], 500.0, Tol<double>());
}

// ----------------------------------------------------------------------------
// Kernels/Host/Transpose.h
// ----------------------------------------------------------------------------

TEST(KernelTests, TransposeLoadAndStore)
{
	namespace k = la::host::kernel;

	constexpr std::size_t lanes = simd::LaneCount<double>();
	constexpr std::size_t nr = lanes + 1;
	constexpr std::size_t nc = lanes + 2;
	std::vector<double> X(nr * nc);
	for (std::size_t c = 0; c < nc; ++c)
		for (std::size_t r = 0; r < nr; ++r)
			X[c * nr + r] = static_cast<double>(r * 100 + c);

	std::vector<double> cache(nr * lanes, 0.0);
	k::LoadTranspose(cache.data(), X.data(), 0, nr, nr);
	for (std::size_t r = 0; r < nr; ++r)
		for (std::size_t c = 0; c < lanes; ++c)
			EXPECT_DOUBLE_EQ(cache[r * lanes + c], static_cast<double>(r * 100 + c));

	std::vector<double> out(nr * nc, 0.0);
	k::StoreTranspose(out.data(), cache.data(), 0, nr, nr);
	for (std::size_t c = 0; c < lanes; ++c)
		for (std::size_t r = 0; r < nr; ++r)
			EXPECT_DOUBLE_EQ(out[c * nr + r], X[c * nr + r]);

	std::vector<double> remCache(nr * lanes, -1.0);
	k::LoadTransposeRemainder(remCache.data(), X.data(), lanes, nr, nc, nr);
	EXPECT_DOUBLE_EQ(remCache[0], static_cast<double>(lanes));
	if (lanes > 2)
	{
		EXPECT_DOUBLE_EQ(remCache[lanes - 1], 0.0);
	}
}

// ----------------------------------------------------------------------------
// Kernels/Host/Lapack/Lapack.h (small + blocked panels)
// ----------------------------------------------------------------------------

TEST(KernelTests, LapackPluSmallAndBlocked)
{
	constexpr auto P = HostDomain();
	for (const std::size_t n : { std::size_t { 5 }, std::size_t { 45 }, std::size_t { 135 } })
	{
		auto A = MakeDiagonallyDominant<double>(n);
		const auto ACopy = A;
		la::Vector<int, P> piv(n);
		ASSERT_TRUE(la::host::kernel::plu::Factor(A.Data(), piv.Data(), A.Rows(), A.LeadingDimension()));

		la::Matrix<double, P> B(n, 2);
		for (std::size_t r = 0; r < n; ++r)
		{
			B(r, 0) = 1.0;
			B(r, 1) = static_cast<double>(r + 1);
		}
		const auto BOrig = B;
		ASSERT_TRUE(la::host::kernel::plu::Solve(B.Data(), A.Data(), piv.Data(), A.Rows(), B.Cols(), A.LeadingDimension(), B.LeadingDimension()));

		la::Matrix<double, P> Check(n, 2);
		la::host::cblas::Multiply(Check, ACopy, B);
		for (std::size_t r = 0; r < n; ++r)
			EXPECT_NEAR(Check(r, 0), BOrig(r, 0), 1e-8);
	}

	// Blocked PLU (n > 64) with pivoting across panels (j = 0 and j = 32) and a singular column
	la::Matrix<double, P> Apiv = MakeDiagonallyDominant<double>(70);
	for (std::size_t c = 0; c < 70; ++c)
	{
		std::swap(Apiv(1, c), Apiv(10, c));
		std::swap(Apiv(33, c), Apiv(65, c));
	}
	la::Vector<int, P> pivSwap(70);
	ASSERT_TRUE(la::host::kernel::plu::Factor(Apiv.Data(), pivSwap.Data(), Apiv.Rows(), Apiv.LeadingDimension()));

	la::Matrix<double, P> Asing = MakeDiagonallyDominant<double>(70);
	for (std::size_t r = 0; r < 70; ++r)
		Asing(r, 40) = 0.0;
	EXPECT_FALSE(la::host::kernel::plu::Factor(Asing.Data(), pivSwap.Data(), Asing.Rows(), Asing.LeadingDimension()));
}

TEST(KernelTests, LapackCholeskySmallAndBlocked)
{
	constexpr auto P = HostDomain();
	for (const std::size_t n : { std::size_t { 5 }, std::size_t { 45 }, std::size_t { 135 } })
	{
		auto A = MakeSpd<double>(n);
		const auto ACopy = A;
		ASSERT_TRUE(la::host::kernel::chol::Factor(A.Data(), A.Rows(), A.LeadingDimension()));

		la::Matrix<double, P> B(n, 2);
		B.Fill(1.0);
		ASSERT_TRUE(la::host::kernel::chol::Solve(B.Data(), A.Data(), A.Rows(), B.Cols(), A.LeadingDimension(), B.LeadingDimension()));

		la::Matrix<double, P> Check(n, 2);
		la::host::cblas::Multiply(Check, ACopy, B);
		for (std::size_t r = 0; r < n; ++r)
			EXPECT_NEAR(Check(r, 0), 1.0, 1e-8);
	}

	// Blocked Cholesky (n > 64) failure in second panel (non-SPD)
	auto AnonSpd = MakeSpd<double>(70);
	AnonSpd(40, 40) = -10.0;
	EXPECT_FALSE(la::host::kernel::chol::Factor(AnonSpd.Data(), AnonSpd.Rows(), AnonSpd.LeadingDimension()));
}

TEST(KernelTests, LapackQrSmallAndBlocked)
{
	constexpr auto P = HostDomain();
	for (const std::size_t n : { std::size_t { 5 }, std::size_t { 45 }, std::size_t { 135 } })
	{
		auto A = MakeDiagonallyDominant<double>(n);
		const auto ACopy = A;
		la::Vector<double, P> tau(n);
		ASSERT_TRUE(la::host::kernel::qr::Factor(A.Data(), tau.Data(), A.Rows(), A.LeadingDimension()));

		la::Matrix<double, P> B(n, 2);
		B.Fill(1.0);
		EXPECT_TRUE(la::host::kernel::qr::Solve(B.Data(), A.Data(), tau.Data(), A.Rows(), B.Cols(), A.LeadingDimension(), B.LeadingDimension()));

		la::Matrix<double, P> Check(n, 2);
		la::host::cblas::Multiply(Check, ACopy, B);
		for (std::size_t r = 0; r < n; ++r)
			EXPECT_NEAR(Check(r, 0), 1.0, 1e-8);
	}

	// Blocked QR (n > 64) with zero column (tauk == 0 branch)
	auto Azero = MakeDiagonallyDominant<double>(70);
	for (std::size_t r = 0; r < 70; ++r)
		Azero(r, 35) = 0.0;
	la::Vector<double, P> tauZero(70);
	ASSERT_TRUE(la::host::kernel::qr::Factor(Azero.Data(), tauZero.Data(), Azero.Rows(), Azero.LeadingDimension()));
	EXPECT_DOUBLE_EQ(tauZero[35], 0.0);
}

TEST(KernelTests, LapackQrLeastSquareSolve)
{
	constexpr auto P = HostDomain();
	la::Matrix<double, P> A(4, 2);
	A(0, 0) = 1.0; A(0, 1) = 0.0;
	A(1, 0) = 0.0; A(1, 1) = 1.0;
	A(2, 0) = 1.0; A(2, 1) = 0.0;
	A(3, 0) = 0.0; A(3, 1) = 1.0;

	la::Matrix<double, P> B(4, 1);
	B(0, 0) = 2.0;
	B(1, 0) = 4.0;
	B(2, 0) = 2.0;
	B(3, 0) = 4.0;

	ASSERT_TRUE(la::host::kernel::qr::Solve(B.Data(), A.Data(), A.Rows(), A.Cols(), B.Cols(), A.LeadingDimension(), B.LeadingDimension()));
	EXPECT_NEAR(B(0, 0), 2.0, Tol<double>());
	EXPECT_NEAR(B(1, 0), 4.0, Tol<double>());
}

TEST(KernelTests, LapackSvdFactor)
{
	constexpr auto P = HostDomain();
	auto A = MakeDiagonallyDominant<double>(4);
	la::Vector<double, P> sigma(4);
	la::Matrix<double, P> U(4, 4);
	la::Matrix<double, P> VT(4, 4);
	ASSERT_TRUE(la::host::kernel::svd::Factor(A.Data(), sigma.Data(), U.Data(), VT.Data(), A.Rows(), A.Cols(), A.LeadingDimension(), U.LeadingDimension(),
											  VT.LeadingDimension()));
	EXPECT_GT(sigma[0], 0.0);
}

TEST(KernelTests, LapackSvdLeastSquareSolve)
{
	constexpr auto P = HostDomain();
	auto A = MakeDiagonallyDominant<double>(4);
	la::Vector<double, P> sigma(4);
	la::Matrix<double, P> B(4, 1);
	B.Fill(1.0);
	const std::size_t rank = la::host::kernel::svd::Solve(B.Data(), A.Data(), sigma.Data(), A.Rows(), A.Cols(), B.Cols(), A.LeadingDimension(), B.LeadingDimension(), 1e-12);
	EXPECT_EQ(rank, 4u);

	la::Matrix<double, P> Check(4, 1);
	la::host::cblas::Multiply(Check, A, B);
	for (std::size_t r = 0; r < 4; ++r)
		EXPECT_NEAR(Check(r, 0), 1.0, 1e-8);
}

TEST(KernelTests, SparseAxpyEdgeAndUnrolled)
{
	std::vector<double> z(8, 1.0);
	const std::vector<double> vals { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
	const std::vector<int> idx { 0, 1, 2, 3, 4, 5 };

	// Early return: nnz == 0 and alpha == 0
	la::host::kernel::SparseAxpy(z.data(), vals.data(), idx.data(), 0, 2.0);
	la::host::kernel::SparseAxpy(z.data(), vals.data(), idx.data(), vals.size(), 0.0);
	EXPECT_DOUBLE_EQ(z[0], 1.0);

	// Unrolled loop (nnz >= 4) + scalar tail
	la::host::kernel::SparseAxpy(z.data(), vals.data(), idx.data(), vals.size(), 2.0);
	for (std::size_t i = 0; i < vals.size(); ++i)
		EXPECT_NEAR(z[i], 1.0 + 2.0 * vals[i], 1e-12);
}

TEST(KernelTests, CsrSpMvSimdRowAndZeroAlphaTranspose)
{
	constexpr std::size_t n = 10;
	std::vector<double> values(n, 2.0);
	std::vector<int> colIdx(n);
	for (std::size_t i = 0; i < n; ++i)
		colIdx[i] = static_cast<int>(i);
	const std::vector<int> rowPtr { 0, static_cast<int>(n) };
	const std::vector<double> x(n, 1.0);
	std::vector<double> y(1, 5.0);

	// Row with nnz >= SIMD lane count, beta == 1
	la::host::kernel::CsrSpMv(y.data(), values.data(), colIdx.data(), rowPtr.data(), 1, n, x.data(), la::MatrixOperation::None, 1.0, 1.0);
	EXPECT_NEAR(y[0], 25.0, 1e-12);

	// Transpose with alpha == 0 and beta == 2
	std::vector<double> yT(n, 3.0);
	const std::vector<double> xT { 1.0 };
	la::host::kernel::CsrSpMv(yT.data(), values.data(), colIdx.data(), rowPtr.data(), 1, n, xT.data(), la::MatrixOperation::Transpose, 0.0, 2.0);
	EXPECT_NEAR(yT[0], 6.0, 1e-12);
}

TEST(KernelTests, CsrSpMmBetaOneAndGeneralBeta)
{
	// 2x2 identity CSR * 2x4 dense matrix (padded to 8 elements to satisfy GCC -Warray-bounds on AVX2/AVX-512 loads)
	const std::array<double, 8> values { 1.0, 1.0 };
	const std::array<int, 8> colIdx { 0, 1 };
	const std::array<int, 3> rowPtr { 0, 1, 2 };
	const std::vector<double> C(2 * 4, 2.0);
	std::vector<double> A(2 * 4, 3.0);

	// beta == 1 with colBlock == 4
	la::host::kernel::CsrSpMm(A.data(), 2, values.data(), colIdx.data(), rowPtr.data(), 2, 2, C.data(), 2, 4, la::MatrixOperation::None, 1.0, 1.0);
	EXPECT_NEAR(A[0], 5.0, 1e-12);

	// General beta == 2 with colBlock == 4
	la::host::kernel::CsrSpMm(A.data(), 2, values.data(), colIdx.data(), rowPtr.data(), 2, 2, C.data(), 2, 4, la::MatrixOperation::None, 1.0, 2.0);
	EXPECT_NEAR(A[0], 12.0, 1e-12);
}

TEST(KernelTests, AddEqualMatrixAllTransposeModes)
{
	std::vector<double> A { 1.0, 2.0, 3.0, 4.0 };
	const std::vector<double> B { 10.0, 20.0, 30.0, 40.0 };

	la::host::kernel::AddEqualMatrix(A.data(), B.data(), 2, 2, 2, 2, la::MatrixOperation::None, la::MatrixOperation::None, 2.0, 1.0);
	EXPECT_NEAR(A[0], 12.0, 1e-12);

	A = { 1.0, 2.0, 3.0, 4.0 };
	la::host::kernel::AddEqualMatrix(A.data(), B.data(), 2, 2, 2, 2, la::MatrixOperation::None, la::MatrixOperation::Transpose, 1.0, 1.0);
	EXPECT_NEAR(A[1], 32.0, 1e-12);

	A = { 1.0, 2.0, 3.0, 4.0 };
	la::host::kernel::AddEqualMatrix(A.data(), B.data(), 2, 2, 2, 2, la::MatrixOperation::Transpose, la::MatrixOperation::None, 1.0, 1.0);
	EXPECT_NEAR(A[1], 22.0, 1e-12);

	A = { 1.0, 2.0, 3.0, 4.0 };
	la::host::kernel::AddEqualMatrix(A.data(), B.data(), 2, 2, 2, 2, la::MatrixOperation::Transpose, la::MatrixOperation::Transpose, 1.0, 1.0);
	EXPECT_NEAR(A[1], 32.0, 1e-12);
}

TEST(KernelTests, ConjugateGradientEdgeAndBreakdown)
{
	// n == 0 via direct invDiag overload
	const auto resEmpty = la::host::kernel::ConjugateGradient<double>(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr);
	EXPECT_TRUE(resEmpty.converged);

	// Zero matrix -> pAp == 0 breakdown
	const std::vector<double> vals { 0.0, 0.0 };
	const std::vector<int> cols { 0, 1 };
	const std::vector<int> rows { 0, 1, 2 };
	const std::vector<double> b { 1.0, 1.0 };
	const std::vector<double> invDiag { 1.0, 1.0 };
	std::vector<double> x { 0.0, 0.0 };
	const auto resZero = la::host::kernel::ConjugateGradient(x.data(), vals.data(), cols.data(), rows.data(), 2, b.data(), invDiag.data(), 10, 1e-12);
	EXPECT_FALSE(resZero.converged);
}

TEST(KernelTests, BiCgStabEdgeAndBreakdown)
{
	// n == 0 via direct invDiag overload
	const auto resEmpty = la::host::kernel::BiCgStab<double>(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr);
	EXPECT_TRUE(resEmpty.converged);

	// Zero matrix -> rHatV == 0 breakdown
	{
		const std::vector<double> vals { 0.0, 0.0 };
		const std::vector<int> cols { 0, 1 };
		const std::vector<int> rows { 0, 1, 2 };
		const std::vector<double> b { 1.0, 1.0 };
		const std::vector<double> invDiag { 1.0, 1.0 };
		std::vector<double> x { 0.0, 0.0 };
		const auto res = la::host::kernel::BiCgStab(x.data(), vals.data(), cols.data(), rows.data(), 2, b.data(), invDiag.data(), 10, 1e-12);
		EXPECT_FALSE(res.converged);
	}

	// Rank-1 singular matrix [[1, 0], [0, 0]] with b = [1, 1] -> s = [0, 1], t = A * s = [0, 0] -> tt == 0 breakdown
	{
		const std::vector<double> vals { 1.0 };
		const std::vector<int> cols { 0 };
		const std::vector<int> rows { 0, 1, 1 };
		const std::vector<double> b { 1.0, 1.0 };
		const std::vector<double> invDiag { 1.0, 1.0 };
		std::vector<double> x { 0.0, 0.0 };
		const auto res = la::host::kernel::BiCgStab(x.data(), vals.data(), cols.data(), rows.data(), 2, b.data(), invDiag.data(), 10, 1e-12);
		EXPECT_FALSE(res.converged);
	}

	// Non-symmetric 2x2 system converging at full-step check (relRes <= tolerance after omega update)
	{
		const std::vector<double> vals { 4.0, 1.0, 2.0, 3.0 };
		const std::vector<int> cols { 0, 1, 0, 1 };
		const std::vector<int> rows { 0, 2, 4 };
		const std::vector<double> b { 5.0, 5.0 };
		const std::vector<double> invDiag { 0.25, 1.0 / 3.0 };
		std::vector<double> x { 0.0, 0.0 };
		const auto res = la::host::kernel::BiCgStab(x.data(), vals.data(), cols.data(), rows.data(), 2, b.data(), invDiag.data(), 10, 1e-12);
		EXPECT_TRUE(res.converged);
		EXPECT_NEAR(x[0], 1.0, 1e-10);
		EXPECT_NEAR(x[1], 1.0, 1e-10);
	}
}

TEST(KernelTests, HostKernelMultiplyEmptyMatrix)
{
	constexpr auto P = HostDomain();
	la::Matrix<double, P> emptyC;
	const la::Matrix<double, P> emptyA;
	const la::Matrix<double, P> emptyB;
	la::host::kernel::Multiply(emptyC.Data(), emptyA.Data(), emptyB.Data(), 0, 0, 0, emptyC.RowStride(), emptyC.ColStride(), emptyA.RowStride(), emptyA.ColStride(),
							   emptyB.RowStride(), emptyB.ColStride());
	EXPECT_TRUE(emptyC.Empty());
}

TEST(KernelTests, LinSpaceNonMultipleOfSimdLanes)
{
	std::array<double, 17> buf {};
	la::host::kernel::LinSpace(buf.data(), 0.0, 16.0, buf.size());
	for (std::size_t i = 0; i < buf.size(); ++i)
		EXPECT_NEAR(buf[i], static_cast<double>(i), 1e-12);
}

TEST(KernelTests, TridiagonalMultiplyRowMajorAccumulate)
{
	constexpr std::size_t M = 4;
	const std::vector<double> lower { 0.0, -1.0, -1.0, -1.0 };
	const std::vector<double> diag { 2.0, 2.0, 2.0, 2.0 };
	const std::vector<double> upper { -1.0, -1.0, -1.0, 0.0 };
	const std::vector<double> X(M, 1.0);
	std::vector<double> out(M, 10.0);

	// 1-column row-major with Add=true hits scalar tail accumulation path
	la::host::kernel::detail::MultiplyRowWiseScalar<true>(out.data(), X.data(), lower.data(), diag.data(), upper.data(), M, 1, 1, 1);
	EXPECT_NEAR(out[0], 11.0, 1e-12);
	EXPECT_NEAR(out[1], 10.0, 1e-12);
	EXPECT_NEAR(out[2], 10.0, 1e-12);
	EXPECT_NEAR(out[3], 11.0, 1e-12);
}

TEST(KernelTests, ConjugateGradientZeroRzOldBreakdown)
{
	// Indefinite preconditioner invDiag = [1, -1] with r = [1, 1] -> rzOld = 0 while pAp = 3 != 0
	const std::vector<double> vals { 2.0, 1.0 };
	const std::vector<int> cols { 0, 1 };
	const std::vector<int> rows { 0, 1, 2 };
	const std::vector<double> b { 1.0, 1.0 };
	const std::vector<double> invDiag { 1.0, -1.0 };
	std::vector<double> x { 0.0, 0.0 };
	const auto res = la::host::kernel::ConjugateGradient(x.data(), vals.data(), cols.data(), rows.data(), 2, b.data(), invDiag.data(), 10, 1e-12);
	EXPECT_FALSE(res.converged);
}

TEST(KernelTests, BiCgStabZeroTtBreakdown)
{
	// A = [[1, 0], [1, 0]], b = [1, 0] -> s = [0, -1], t = A*s = [0, 0]
	const std::vector<double> vals { 1.0, 1.0 };
	const std::vector<int> cols { 0, 0 };
	const std::vector<int> rows { 0, 1, 2 };
	const std::vector<double> b { 1.0, 0.0 };
	const std::vector<double> invDiag { 1.0, 1.0 };
	std::vector<double> x { 0.0, 0.0 };
	const auto res = la::host::kernel::BiCgStab(x.data(), vals.data(), cols.data(), rows.data(), 2, b.data(), invDiag.data(), 10, 1e-12);
	EXPECT_FALSE(res.converged);
}

TEST(KernelTests, BiCgStabZeroOmegaBreakdown)
{
	// A = [[1, 1], [1, 0]], b = [1, 0] -> s = [0, -1], t = [-1, 0], t.s = 0
	const std::vector<double> vals { 1.0, 1.0, 1.0 };
	const std::vector<int> cols { 0, 1, 0 };
	const std::vector<int> rows { 0, 2, 3 };
	const std::vector<double> b { 1.0, 0.0 };
	const std::vector<double> invDiag { 1.0, 1.0 };
	std::vector<double> x { 0.0, 0.0 };
	const auto res = la::host::kernel::BiCgStab(x.data(), vals.data(), cols.data(), rows.data(), 2, b.data(), invDiag.data(), 10, 1e-12);
	EXPECT_FALSE(res.converged);
}

TEST(KernelTests, BiCgStabFullStepConvergence)
{
	// A = [[1, 0], [1, 2]], b = [1, 0] -> converges at full-step relRes <= tol check
	const std::vector<double> vals { 1.0, 1.0, 2.0 };
	const std::vector<int> cols { 0, 0, 1 };
	const std::vector<int> rows { 0, 1, 3 };
	const std::vector<double> b { 1.0, 0.0 };
	const std::vector<double> invDiag { 1.0, 1.0 };
	std::vector<double> x { 0.0, 0.0 };
	const auto res = la::host::kernel::BiCgStab(x.data(), vals.data(), cols.data(), rows.data(), 2, b.data(), invDiag.data(), 10, 1e-12);
	EXPECT_TRUE(res.converged);
	EXPECT_NEAR(x[0], 1.0, 1e-12);
	EXPECT_NEAR(x[1], -0.5, 1e-12);
}

TEST(KernelTests, BiCgStabZeroRhoBreakdown)
{
	// A = [[1, 0, 0], [1, 2, 0], [1, 0, 3]], b = [1, 0, 0] -> r1[0] == 0 so rho == 0 on iter 2
	constexpr std::array<double, 16> vals { 1.0, 1.0, 2.0, 1.0, 3.0 };
	constexpr std::array<int, 16> cols { 0, 0, 1, 0, 2 };
	constexpr std::array<int, 4> rows { 0, 1, 3, 5 };
	constexpr std::array<double, 3> b { 1.0, 0.0, 0.0 };
	constexpr std::array<double, 3> invDiag { 1.0, 1.0, 1.0 };
	std::array<double, 3> x { 0.0, 0.0, 0.0 };
	const auto res = la::host::kernel::BiCgStab(x.data(), vals.data(), cols.data(), rows.data(), 3, b.data(), invDiag.data(), 10, 1e-12);
	EXPECT_FALSE(res.converged);
}

TEST(KernelTests, HostKernelBlasExtensionsAndSparseSimdCoverage)
{
	// Reciprocal with float lanes remainder (count = 18 -> 2x8 + 2)
	for (const std::size_t recCount : { std::size_t { 18 }, std::size_t { 42 } })
	{
		std::vector<float> rec(recCount, 2.0f);
		la::host::kernel::Reciprocal(rec.data(), rec.size());
		for (const float v : rec)
			EXPECT_NEAR(v, 0.5f, 1e-6f);
	}

	// Strided LinSpace with float 4*lanes + lanes + tail (count = 43, incX = 2)
	std::vector<float> ls(86, 0.0f);
	la::host::kernel::LinSpace(ls.data(), 0.0f, 42.0f, 43, 2);
	EXPECT_NEAR(ls[0], 0.0f, 1e-5f);
	EXPECT_NEAR(ls[84], 42.0f, 1e-4f);

	// ScaledMultiplyAdd with beta == 1.0
	std::vector<double> axpyX { 1.0, 2.0, 3.0, 4.0 };
	const std::vector<double> axpyY { 2.0, 3.0, 4.0, 5.0 };
	la::host::kernel::ScaledMultiplyAdd(axpyX.data(), axpyY.data(), 2.0, 1.0, axpyX.size());
	EXPECT_NEAR(axpyX[0], 5.0, 1e-12);

	// Empty Dot
	double d1 = 0.0;
	double d2 = 0.0;
	double d3 = 0.0;
	la::host::kernel::Dot(&d1, &d2, &d3, 0, 4, 1, 0);

	// Large-row CSR SpMV & SpMM (nnz in row 0 = 38 -> exercises 4*lanes, lanes, halfLanes in float)
	constexpr std::size_t n = 40;
	std::vector<float> values(38, 1.0f);
	std::vector<int> colIdx(38);
	for (int i = 0; i < 38; ++i)
		colIdx[static_cast<std::size_t>(i)] = i;
	std::vector<int> rowPtr(n + 1, 38);
	rowPtr[0] = 0;
	std::vector<float> vecX(n, 1.0f);
	std::vector<float> vecY(n, 0.0f);
	la::host::kernel::CsrSpMv(vecY.data(), values.data(), colIdx.data(), rowPtr.data(), n, n, vecX.data(), la::MatrixOperation::None, 1.0f, 0.0f);
	EXPECT_NEAR(vecY[0], 38.0f, 1e-4f);

	std::vector<float> matC(n * 4, 1.0f);
	std::vector<float> matA(n * 4, 0.0f);
	la::host::kernel::CsrSpMm(matA.data(), n, values.data(), colIdx.data(), rowPtr.data(), n, n, matC.data(), n, 4, la::MatrixOperation::None, 1.0f, 0.0f);
	EXPECT_NEAR(matA[0], 38.0f, 1e-4f);

	// Tridiagonal Dot with M = 69 (exercises 4*lanes, lanes, and scalar tail)
	std::vector<float> triL(69, -1.0f);
	std::vector<float> triD(69, 4.0f);
	std::vector<float> triU(69, -1.0f);
	std::vector<float> triX(69, 1.0f);
	std::vector<float> triY(69, 0.0f);
	la::host::kernel::Dot(triY.data(), triL.data(), triD.data(), triU.data(), triX.data(), 69);
	EXPECT_NEAR(triY[0], 3.0f, 1e-5f);
	EXPECT_NEAR(triY[1], 2.0f, 1e-5f);
}

TEST(KernelTests, HostKernelBurnAtBothEndsEdgeCases)
{
	// n = 1
	{
		const std::array<double, 1> l { 0.0 };
		const std::array<double, 1> d { 2.0 };
		const std::array<double, 1> u { 0.0 };
		std::array<double, 1> mult {};
		std::array<double, 1> invD {};
		std::array<double, 1> back {};
		double topMid = 0.0;
		double botMid = 0.0;
		la::host::kernel::FactorBurnAtBothEnds(mult.data(), invD.data(), back.data(), topMid, botMid, l.data(), d.data(), u.data(), 1);

		const std::array<double, 1> b { 6.0 };
		std::array<double, 1> x { 0.0 };
		la::host::kernel::SolveBurnAtBothEnds(x.data(), b.data(), mult.data(), invD.data(), back.data(), topMid, botMid, 1);
		EXPECT_NEAR(x[0], 3.0, 1e-12);

		std::array<double, 1> xStrided { 0.0 };
		la::host::kernel::SolveBurnAtBothEnds(xStrided.data(), b.data(), mult.data(), invD.data(), back.data(), topMid, botMid, 1, 2, 2);
		EXPECT_NEAR(xStrided[0], 3.0, 1e-12);

		std::array<double, 1> xInPlace { 6.0 };
		la::host::kernel::SolveBurnAtBothEnds(xInPlace.data(), mult.data(), invD.data(), back.data(), topMid, botMid, 1);
		EXPECT_NEAR(xInPlace[0], 3.0, 1e-12);
	}

	// Strided n = 6 (even) and n = 7 (odd) for SolveBurnAtBothEnds and FusedMultiplySolveBurnAtBothEnds
	for (const std::size_t n : { std::size_t { 6 }, std::size_t { 7 } })
	{
		std::vector<double> l(n, -1.0);
		std::vector<double> d(n, 4.0);
		std::vector<double> u(n, -1.0);
		l.at(0) = 0.0;
		u.at(n - 1) = 0.0;

		std::vector<double> mult(n, 0.0);
		std::vector<double> invD(n, 0.0);
		std::vector<double> back(n, 0.0);
		double topMid = 0.0;
		double botMid = 0.0;
		la::host::kernel::FactorBurnAtBothEnds(mult.data(), invD.data(), back.data(), topMid, botMid, l.data(), d.data(), u.data(), n);

		std::vector<double> b(n * 2, 0.0);
		std::vector<double> x(n * 2, 0.0);
		for (std::size_t i = 0; i < n; ++i)
			b[i * 2] = 1.0;

		la::host::kernel::SolveBurnAtBothEnds(x.data(), b.data(), mult.data(), invD.data(), back.data(), topMid, botMid, n, 2, 2);
		la::host::kernel::SolveBurnAtBothEnds(x.data(), mult.data(), invD.data(), back.data(), topMid, botMid, n, 2);
		la::host::kernel::FusedMultiplySolveBurnAtBothEnds(x.data(), b.data(), l.data(), d.data(), u.data(), mult.data(), invD.data(), back.data(), topMid, botMid, n, 2, 2);
		EXPECT_NEAR(x[0], 1.0, 1e-12);
	}

	// Spike4 with n = 259 (rem = 3) and off-diagonal > diagonal to exercise 6x6 pivoting (piv != col)
	{
		constexpr std::size_t n = 259;
		using Tdm = la::TridiagonalMatrix<double, la::MemoryDomain::Host>;
		std::vector<typename Tdm::Row> rows;
		rows.reserve(n);
		rows.emplace_back(0.0, 1.0, 2.0);
		for (std::size_t i = 1; i + 1 < n; ++i)
			rows.emplace_back(2.0, 1.0, 2.0);
		rows.emplace_back(2.0, 1.0, 0.0);
		Tdm tri(rows);
		la::BurnAtBothEndsTridiagonalSolver<double, la::MemoryDomain::Host> solver;
		ASSERT_TRUE(solver.Factor(tri));
		la::host::Vector<double> b(n, 1.0);
		la::host::Vector<double> x(n, 0.0);
		EXPECT_TRUE(solver.Solve(x, b));
		EXPECT_NEAR(x[0] + 2.0 * x[1], 1.0, 1e-10);
	}
}
