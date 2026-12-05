#include "../../LinearAlgebra/LinearAlgebra.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level2.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level3.h"
#include "Dense/Tensor/Tensor.h"

#include "IgnoreWarning.h"
__START_IGNORING_WARNINGS__
#include <gtest/gtest.h>
__STOP_IGNORING_WARNINGS__

#include <cmath>
#include <cstddef>
#include <type_traits>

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

	template<typename RealT>
	constexpr RealT Tol() noexcept
	{
		if constexpr (std::is_same_v<RealT, float>)
			return RealT { 1e-4f };
		else
			return RealT { 1e-10 };
	}

	template<typename RealT>
	void RunCblasLevel1()
	{
		constexpr auto P = HostProvider();
		namespace cblas = la::host::cblas;

		la::Vector<RealT, P> x(5);
		la::Vector<RealT, P> y(5);
		for (std::size_t i = 0; i < 5; ++i)
		{
			x[i] = static_cast<RealT>(i + 1);
			y[i] = (i % 2 == 0) ? RealT { 2 } : RealT { -3 };
		}

		EXPECT_NEAR(cblas::Dot(x, y), RealT { 0 }, Tol<RealT>());
		EXPECT_NEAR(cblas::EuclideanNorm(x), std::sqrt(RealT { 55 }), Tol<RealT>());
		EXPECT_NEAR(cblas::AbsoluteSum(y), RealT { 12 }, Tol<RealT>());

		la::ColumnWiseMatrix<RealT, P> M(3, 4);
		for (std::size_t r = 0; r < 3; ++r)
			for (std::size_t c = 0; c < 4; ++c)
				M(r, c) = static_cast<RealT>((r + 1) * 10 + (c + 1));

		auto r0 = M.Row(0);
		auto r1 = M.Row(1);
		EXPECT_EQ(r0.Stride(), M.PaddedRows());
		EXPECT_EQ(r1.Stride(), M.PaddedRows());
		EXPECT_NEAR(cblas::Dot(r0, r1), RealT { 1130 }, Tol<RealT>());
		EXPECT_NEAR(cblas::AbsoluteSum(r0), RealT { 50 }, Tol<RealT>());
		EXPECT_NEAR(cblas::EuclideanNorm(r0), std::sqrt(RealT { 630 }), Tol<RealT>());

		cblas::ScaledMultiplyAddEqual(r1, r0, RealT { -2 });
		for (std::size_t c = 0; c < 4; ++c)
			EXPECT_NEAR(r1[c], -static_cast<RealT>(c + 1), Tol<RealT>());

		cblas::Scale(r1, RealT { -3 });
		for (std::size_t c = 0; c < 4; ++c)
			EXPECT_NEAR(r1[c], RealT { 3 } * static_cast<RealT>(c + 1), Tol<RealT>());

		EXPECT_NEAR(M(2, 0), RealT { 31 }, Tol<RealT>());
		EXPECT_NEAR(M(2, 3), RealT { 34 }, Tol<RealT>());
	}

	template<typename RealT, typename MatT>
	void RunCblasLevel2()
	{
		constexpr auto P = HostProvider();
		namespace cblas = la::host::cblas;

		MatT full(5, 6);
		full.Fill(RealT { -99 });
		auto A = full.SubMatrix(1, 3, 1, 4);
		for (std::size_t r = 0; r < 3; ++r)
			for (std::size_t c = 0; c < 4; ++c)
				A(r, c) = static_cast<RealT>(r * 4 + c + 1);

		la::Vector<RealT, P> x(4);
		x[0] = 1;
		x[1] = -1;
		x[2] = 2;
		x[3] = 0.5;
		la::Vector<RealT, P> y(3);
		y[0] = 10;
		y[1] = 20;
		y[2] = 30;

		cblas::Dot<la::MatrixOperation::NoOp>(y, A, x, RealT { 2 }, RealT { 0.5 });
		EXPECT_NEAR(y[0], RealT { 19 }, Tol<RealT>());
		EXPECT_NEAR(y[1], RealT { 44 }, Tol<RealT>());
		EXPECT_NEAR(y[2], RealT { 69 }, Tol<RealT>());

		la::Vector<RealT, P> z(3);
		z[0] = 1;
		z[1] = 2;
		z[2] = -1;
		la::Vector<RealT, P> yT(4);
		la::Zero(yT);
		cblas::Dot<la::MatrixOperation::Transpose>(yT, A, z, RealT { 1 }, RealT { 0 });
		EXPECT_NEAR(yT[0], RealT { 2 }, Tol<RealT>());
		EXPECT_NEAR(yT[1], RealT { 4 }, Tol<RealT>());
		EXPECT_NEAR(yT[2], RealT { 6 }, Tol<RealT>());
		EXPECT_NEAR(yT[3], RealT { 8 }, Tol<RealT>());

		MatT U(3, 3);
		la::Zero(U);
		U(0, 0) = 2;
		U(0, 1) = 1;
		U(0, 2) = -1;
		U(1, 1) = 4;
		U(1, 2) = 2;
		U(2, 2) = 5;
		la::Vector<RealT, P> bU(3);
		bU[0] = 1;
		bU[1] = 14;
		bU[2] = 15;
		cblas::TriangularSolve<la::TriangularMatrixType::Upper, la::DiagonalType::NonUnit, la::MatrixOperation::NoOp>(bU, U);
		EXPECT_NEAR(bU[0], RealT { 1 }, Tol<RealT>());
		EXPECT_NEAR(bU[1], RealT { 2 }, Tol<RealT>());
		EXPECT_NEAR(bU[2], RealT { 3 }, Tol<RealT>());

		la::Vector<RealT, P> bUT(3);
		bUT[0] = 2;
		bUT[1] = 9;
		bUT[2] = 18;
		cblas::TriangularSolve<la::TriangularMatrixType::Upper, la::DiagonalType::NonUnit, la::MatrixOperation::Transpose>(bUT, U);
		EXPECT_NEAR(bUT[0], RealT { 1 }, Tol<RealT>());
		EXPECT_NEAR(bUT[1], RealT { 2 }, Tol<RealT>());
		EXPECT_NEAR(bUT[2], RealT { 3 }, Tol<RealT>());

		MatT L(3, 3);
		la::Zero(L);
		L(1, 0) = 2;
		L(2, 0) = -1;
		L(2, 1) = 3;
		la::Vector<RealT, P> bL(3);
		bL[0] = 1;
		bL[1] = 4;
		bL[2] = 8;
		cblas::TriangularSolve<la::TriangularMatrixType::Lower, la::DiagonalType::Unit, la::MatrixOperation::NoOp>(bL, L);
		EXPECT_NEAR(bL[0], RealT { 1 }, Tol<RealT>());
		EXPECT_NEAR(bL[1], RealT { 2 }, Tol<RealT>());
		EXPECT_NEAR(bL[2], RealT { 3 }, Tol<RealT>());
	}

	template<typename RealT, typename MatCT, typename MatAT, typename MatBT>
	void RunCblasLevel3()
	{
		namespace cblas = la::host::cblas;

		MatAT A(2, 3);
		MatBT B(3, 4);
		for (std::size_t r = 0; r < 2; ++r)
			for (std::size_t c = 0; c < 3; ++c)
				A(r, c) = static_cast<RealT>(r * 3 + c + 1);
		for (std::size_t r = 0; r < 3; ++r)
			for (std::size_t c = 0; c < 4; ++c)
				B(r, c) = static_cast<RealT>(r * 4 + c + 1);

		MatCT Cfull(4, 6);
		Cfull.Fill(RealT { 2 });
		auto C = Cfull.SubMatrix(1, 2, 1, 4);
		cblas::Multiply<la::MatrixOperation::NoOp, la::MatrixOperation::NoOp>(C, A, B, RealT { 2 }, RealT { 0.5 });

		for (std::size_t i = 0; i < 2; ++i)
		{
			for (std::size_t j = 0; j < 4; ++j)
			{
				RealT ref = 0;
				for (std::size_t p = 0; p < 3; ++p)
					ref += A(i, p) * B(p, j);
				EXPECT_NEAR(C(i, j), RealT { 1 } + RealT { 2 } * ref, static_cast<RealT>(1e-3));
			}
		}

		MatAT AT(3, 2);
		for (std::size_t r = 0; r < 2; ++r)
			for (std::size_t c = 0; c < 3; ++c)
				AT(c, r) = A(r, c);
		MatBT BT(4, 3);
		for (std::size_t r = 0; r < 3; ++r)
			for (std::size_t c = 0; c < 4; ++c)
				BT(c, r) = B(r, c);

		MatCT C2(2, 4);
		la::Zero(C2);
		cblas::Multiply<la::MatrixOperation::Transpose, la::MatrixOperation::Transpose>(C2, AT, BT, RealT { 1 }, RealT { 0 });
		for (std::size_t i = 0; i < 2; ++i)
		{
			for (std::size_t j = 0; j < 4; ++j)
			{
				RealT ref = 0;
				for (std::size_t p = 0; p < 3; ++p)
					ref += A(i, p) * B(p, j);
				EXPECT_NEAR(C2(i, j), ref, static_cast<RealT>(1e-3));
			}
		}
	}

	template<typename RealT, typename MatT>
	void RunLapacke()
	{
		constexpr auto P = HostProvider();
		namespace lapacke = la::host::lapacke;

		MatT Aorig(4, 4);
		for (std::size_t r = 0; r < 4; ++r)
			for (std::size_t c = 0; c < 4; ++c)
				Aorig(r, c) = (r == c) ? RealT { 10 } : static_cast<RealT>((r + c) % 3 + 1);

		MatT Xtrue(4, 2);
		for (std::size_t r = 0; r < 4; ++r)
		{
			Xtrue(r, 0) = static_cast<RealT>(r + 1);
			Xtrue(r, 1) = static_cast<RealT>(4 - r);
		}

		{
			MatT A = Aorig;
			la::Vector<int, P> piv(4);
			EXPECT_TRUE(lapacke::plu::Factor(A, piv));

			MatT B(4, 2);
			la::Multiply(B, Aorig, Xtrue);
			EXPECT_TRUE(lapacke::plu::Solve<la::MatrixOperation::NoOp>(B, A, piv));
			for (std::size_t r = 0; r < 4; ++r)
				for (std::size_t c = 0; c < 2; ++c)
					EXPECT_NEAR(B(r, c), Xtrue(r, c), static_cast<RealT>(1e-4));

			MatT BT(4, 2);
			la::Multiply<la::MatrixOperation::Transpose, la::MatrixOperation::NoOp>(BT, Aorig, Xtrue);
			EXPECT_TRUE(lapacke::plu::Solve<la::MatrixOperation::Transpose>(BT, A, piv));
			for (std::size_t r = 0; r < 4; ++r)
				for (std::size_t c = 0; c < 2; ++c)
					EXPECT_NEAR(BT(r, c), Xtrue(r, c), static_cast<RealT>(1e-4));
		}

		{
			MatT S(3, 3);
			la::Zero(S);
			S(0, 0) = 1;
			S(1, 1) = 2;
			la::Vector<int, P> piv(3);
			EXPECT_FALSE(lapacke::plu::Factor(S, piv));
		}

		{
			MatT Spd(4, 4);
			for (std::size_t r = 0; r < 4; ++r)
				for (std::size_t c = 0; c < 4; ++c)
					Spd(r, c) = (r == c) ? RealT { 12 } : RealT { 1 };

			MatT F = Spd;
			EXPECT_TRUE(lapacke::chol::Factor(F));

			MatT B(4, 2);
			la::Multiply(B, Spd, Xtrue);
			EXPECT_TRUE(lapacke::chol::Solve(B, F));
			for (std::size_t r = 0; r < 4; ++r)
				for (std::size_t c = 0; c < 2; ++c)
					EXPECT_NEAR(B(r, c), Xtrue(r, c), static_cast<RealT>(1e-4));
		}

		{
			MatT NonSpd(2, 2);
			NonSpd(0, 0) = 1;
			NonSpd(0, 1) = 5;
			NonSpd(1, 0) = 5;
			NonSpd(1, 1) = 1;
			EXPECT_FALSE(lapacke::chol::Factor(NonSpd));
		}
	}

	template<typename TensorT>
	void CheckTensorLayout()
	{
		TensorT T(2, 3, 4);
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j < 3; ++j)
				for (std::size_t k = 0; k < 4; ++k)
					T(i, j, k) = static_cast<double>(i * 100 + j * 10 + k);

		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j < 3; ++j)
				for (std::size_t k = 0; k < 4; ++k)
					EXPECT_DOUBLE_EQ(T(i, j, k), static_cast<double>(i * 100 + j * 10 + k));
	}
}	 // namespace

TEST(BackendTests, CblasLevel1)
{
	RunCblasLevel1<float>();
	RunCblasLevel1<double>();
}

TEST(BackendTests, CblasLevel2)
{
	constexpr auto P = HostProvider();
	RunCblasLevel2<float, la::ColumnWiseMatrix<float, P>>();
	RunCblasLevel2<float, la::RowWiseMatrix<float, P>>();
	RunCblasLevel2<double, la::ColumnWiseMatrix<double, P>>();
	RunCblasLevel2<double, la::RowWiseMatrix<double, P>>();
}

TEST(BackendTests, CblasLevel3)
{
	constexpr auto P = HostProvider();
	RunCblasLevel3<float, la::ColumnWiseMatrix<float, P>, la::ColumnWiseMatrix<float, P>, la::ColumnWiseMatrix<float, P>>();
	RunCblasLevel3<float, la::RowWiseMatrix<float, P>, la::RowWiseMatrix<float, P>, la::RowWiseMatrix<float, P>>();
	RunCblasLevel3<float, la::ColumnWiseMatrix<float, P>, la::RowWiseMatrix<float, P>, la::ColumnWiseMatrix<float, P>>();
	RunCblasLevel3<float, la::RowWiseMatrix<float, P>, la::ColumnWiseMatrix<float, P>, la::RowWiseMatrix<float, P>>();
	RunCblasLevel3<double, la::ColumnWiseMatrix<double, P>, la::ColumnWiseMatrix<double, P>, la::ColumnWiseMatrix<double, P>>();
	RunCblasLevel3<double, la::RowWiseMatrix<double, P>, la::RowWiseMatrix<double, P>, la::RowWiseMatrix<double, P>>();
	RunCblasLevel3<double, la::ColumnWiseMatrix<double, P>, la::RowWiseMatrix<double, P>, la::ColumnWiseMatrix<double, P>>();
	RunCblasLevel3<double, la::RowWiseMatrix<double, P>, la::ColumnWiseMatrix<double, P>, la::RowWiseMatrix<double, P>>();
}

TEST(BackendTests, LapackePluAndCholesky)
{
	constexpr auto P = HostProvider();
	RunLapacke<float, la::ColumnWiseMatrix<float, P>>();
	RunLapacke<float, la::RowWiseMatrix<float, P>>();
	RunLapacke<double, la::ColumnWiseMatrix<double, P>>();
	RunLapacke<double, la::RowWiseMatrix<double, P>>();
}

template<typename RealT, typename MatT>
static void RunLapackeQr()
{
	constexpr auto P = HostProvider();
	namespace lapacke = la::host::lapacke;

	MatT Aorig(3, 3);
	Aorig(0, 0) = 2;
	Aorig(0, 1) = 1;
	Aorig(0, 2) = 0;
	Aorig(1, 0) = 1;
	Aorig(1, 1) = 3;
	Aorig(1, 2) = 1;
	Aorig(2, 0) = 0;
	Aorig(2, 1) = 1;
	Aorig(2, 2) = 2;

	MatT Xtrue(3, 2);
	for (std::size_t r = 0; r < 3; ++r)
	{
		Xtrue(r, 0) = static_cast<RealT>(r + 1);
		Xtrue(r, 1) = static_cast<RealT>(3 - r);
	}

	{
		MatT A = Aorig;
		la::Vector<RealT, P> tau(3);
		EXPECT_TRUE(lapacke::qr::Factor(A, tau));

		MatT B(3, 2);
		la::Multiply(B, Aorig, Xtrue);
		EXPECT_TRUE(lapacke::qr::Solve<la::MatrixOperation::NoOp>(B, A, tau));
		for (std::size_t r = 0; r < 3; ++r)
			for (std::size_t c = 0; c < 2; ++c)
				EXPECT_NEAR(B(r, c), Xtrue(r, c), static_cast<RealT>(1e-4));

		MatT BT(3, 2);
		la::Multiply<la::MatrixOperation::Transpose, la::MatrixOperation::NoOp>(BT, Aorig, Xtrue);
		EXPECT_TRUE(lapacke::qr::Solve<la::MatrixOperation::Transpose>(BT, A, tau));
		for (std::size_t r = 0; r < 3; ++r)
			for (std::size_t c = 0; c < 2; ++c)
				EXPECT_NEAR(BT(r, c), Xtrue(r, c), static_cast<RealT>(1e-4));
	}

	{
		MatT A = Aorig;
		MatT B(3, 2);
		la::Multiply(B, Aorig, Xtrue);
		EXPECT_TRUE(lapacke::qr::Solve<la::MatrixOperation::NoOp>(B, A));
		for (std::size_t r = 0; r < 3; ++r)
			for (std::size_t c = 0; c < 2; ++c)
				EXPECT_NEAR(B(r, c), Xtrue(r, c), static_cast<RealT>(1e-4));
	}
}

template<typename RealT, typename MatT>
static void RunLapackeSvd()
{
	constexpr auto P = HostProvider();
	namespace lapacke = la::host::lapacke;

	MatT Aorig(3, 3);
	Aorig(0, 0) = 2;
	Aorig(0, 1) = 1;
	Aorig(0, 2) = 0;
	Aorig(1, 0) = 1;
	Aorig(1, 1) = 3;
	Aorig(1, 2) = 1;
	Aorig(2, 0) = 0;
	Aorig(2, 1) = 1;
	Aorig(2, 2) = 2;

	MatT Xtrue(3, 2);
	for (std::size_t r = 0; r < 3; ++r)
	{
		Xtrue(r, 0) = static_cast<RealT>(r + 1);
		Xtrue(r, 1) = static_cast<RealT>(3 - r);
	}

	{
		MatT A = Aorig;
		la::Vector<RealT, P> sigma(3);
		MatT U(3, 3);
		MatT VT(3, 3);
		EXPECT_TRUE(lapacke::svd::Factor(A, sigma, U, VT));

		MatT B(3, 2);
		la::Multiply(B, Aorig, Xtrue);
		EXPECT_TRUE(lapacke::svd::Solve(B, sigma, U, VT));
		for (std::size_t r = 0; r < 3; ++r)
			for (std::size_t c = 0; c < 2; ++c)
				EXPECT_NEAR(B(r, c), Xtrue(r, c), static_cast<RealT>(1e-4));
	}

	{
		MatT A = Aorig;
		la::Vector<RealT, P> sigma(3);
		MatT B(3, 2);
		la::Multiply(B, Aorig, Xtrue);
		EXPECT_TRUE(lapacke::svd::Solve(B, A, sigma));
		for (std::size_t r = 0; r < 3; ++r)
			for (std::size_t c = 0; c < 2; ++c)
				EXPECT_NEAR(B(r, c), Xtrue(r, c), static_cast<RealT>(1e-4));
	}
}

TEST(BackendTests, LapackeQr)
{
	constexpr auto P = HostProvider();
	RunLapackeQr<float, la::ColumnWiseMatrix<float, P>>();
	RunLapackeQr<float, la::RowWiseMatrix<float, P>>();
	RunLapackeQr<double, la::ColumnWiseMatrix<double, P>>();
	RunLapackeQr<double, la::RowWiseMatrix<double, P>>();
}

TEST(BackendTests, LapackeSvd)
{
	constexpr auto P = HostProvider();
	RunLapackeSvd<float, la::ColumnWiseMatrix<float, P>>();
	RunLapackeSvd<float, la::RowWiseMatrix<float, P>>();
	RunLapackeSvd<double, la::ColumnWiseMatrix<double, P>>();
	RunLapackeSvd<double, la::RowWiseMatrix<double, P>>();
}

TEST(BackendTests, TensorAllSixLayouts)
{
	constexpr auto P = HostProvider();
	CheckTensorLayout<la::ColumnRowDepthTensor<double, P>>();
	CheckTensorLayout<la::ColumnDepthRowTensor<double, P>>();
	CheckTensorLayout<la::RowColumnDepthTensor<double, P>>();
	CheckTensorLayout<la::RowDepthColumnTensor<double, P>>();
	CheckTensorLayout<la::DepthColumnRowTensor<double, P>>();
	CheckTensorLayout<la::DepthRowColumnTensor<double, P>>();
}

TEST(BackendTests, CompileTimeFor)
{
	int sum = 0;
	la::For<5>([&](auto idx) { sum += static_cast<int>(decltype(idx)::value); });
	EXPECT_EQ(sum, 10);
}

TEST(BackendTests, Sentinel)
{
	const double bad = la::Sentinel<double>();
	EXPECT_FALSE(la::IsValid(bad));
	EXPECT_TRUE(la::IsValid(42.0));
}

TEST(BackendTests, PortedSolversAndTridiagonalKernels)
{
	constexpr auto P = HostProvider();

	la::ColumnWiseMatrix<double, P> A(3, 3);
	A(0, 0) = 4.0;
	A(0, 1) = 1.0;
	A(0, 2) = 0.0;
	A(1, 0) = 1.0;
	A(1, 1) = 5.0;
	A(1, 2) = 1.0;
	A(2, 0) = 0.0;
	A(2, 1) = 1.0;
	A(2, 2) = 6.0;

	la::ColumnWiseMatrix<double, P> b(3, 1);
	b(0, 0) = 5.0;
	b(1, 0) = 7.0;
	b(2, 0) = 7.0;

	{
		la::PluSolver<std::dynamic_extent, double, P> plu(A);
		la::ColumnWiseMatrix<double, P> x(3, 1);
		EXPECT_TRUE(plu.IsValid());
		EXPECT_TRUE(plu.Solve(x, b));
		EXPECT_NEAR(x(0, 0), 1.0, 1e-10);
		EXPECT_NEAR(x(1, 0), 1.0, 1e-10);
		EXPECT_NEAR(x(2, 0), 1.0, 1e-10);
	}
	{
		la::CholeskySolver<std::dynamic_extent, double, P> chol(A);
		la::ColumnWiseMatrix<double, P> x(3, 1);
		EXPECT_TRUE(chol.Solve(x, b));
		EXPECT_NEAR(x(0, 0), 1.0, 1e-10);
		EXPECT_NEAR(x(1, 0), 1.0, 1e-10);
		EXPECT_NEAR(x(2, 0), 1.0, 1e-10);
	}
	{
		la::QrSolver<std::dynamic_extent, double, P> qr(A);
		la::ColumnWiseMatrix<double, P> x(3, 1);
		EXPECT_TRUE(qr.Solve(x, b));
		EXPECT_NEAR(x(0, 0), 1.0, 1e-10);
		EXPECT_NEAR(x(1, 0), 1.0, 1e-10);
		EXPECT_NEAR(x(2, 0), 1.0, 1e-10);
	}
	{
		la::SvdSolver<std::dynamic_extent, std::dynamic_extent, double, P> svd(A);
		la::ColumnWiseMatrix<double, P> x(3, 1);
		EXPECT_TRUE(svd.Solve(x, b));
		EXPECT_NEAR(x(0, 0), 1.0, 1e-10);
		EXPECT_NEAR(x(1, 0), 1.0, 1e-10);
		EXPECT_NEAR(x(2, 0), 1.0, 1e-10);
	}
	{
		la::ColumnWiseMatrix<double, P> aCopy(A);
		la::LeastSquaresSolver ls(aCopy);
		la::ColumnWiseMatrix<double, P> x(3, 1);
		EXPECT_TRUE(ls.Solve(x, b, false));
		EXPECT_NEAR(x(0, 0), 1.0, 1e-10);
		EXPECT_NEAR(x(1, 0), 1.0, 1e-10);
		EXPECT_NEAR(x(2, 0), 1.0, 1e-10);
	}
	{
		la::DampedLeastSquaresSolver<std::dynamic_extent, double, P> dls(3, 3);
		la::Vector<double, P> bVec(3);
		bVec[0] = 5.0;
		bVec[1] = 7.0;
		bVec[2] = 7.0;
		dls.Factor(A, bVec);
		EXPECT_TRUE(dls.IsFullRank());
		la::Vector<double, P> xVec(3);
		dls.Solve(xVec);
		EXPECT_NEAR(xVec[0], 1.0, 1e-10);
		EXPECT_NEAR(xVec[1], 1.0, 1e-10);
		EXPECT_NEAR(xVec[2], 1.0, 1e-10);
	}
	{
		la::Vector<double, P> lower(4, -1.0);
		la::Vector<double, P> diag(4, 4.0);
		la::Vector<double, P> upper(4, -1.0);
		lower[0] = 0.0;
		upper[3] = 0.0;
		la::TridiagonalMatrix<double, P> T(lower, diag, upper);

		la::Vector<double, P> xVec(4, 1.0);
		la::host::kernel::DotEqual(xVec.Data(), lower.Data(), diag.Data(), upper.Data(), 4);
		la::TridiagonalSolver<double, P> triSolver(T);
		triSolver.Factor();
		EXPECT_TRUE(triSolver.Solve(xVec));
		for (std::size_t i = 0; i < 4; ++i)
			EXPECT_NEAR(xVec[i], 1.0, 1e-10);

		la::ColumnWiseMatrix<double, P> X(4, 2, 1.0);
		la::host::kernel::MultiplyEqual(X.Data(), X.LeadingDimension(), X.Cols(), lower.Data(), diag.Data(), upper.Data(), 4);
		EXPECT_TRUE(triSolver.Solve(X));
		for (std::size_t j = 0; j < 2; ++j)
		{
			for (std::size_t i = 0; i < 4; ++i)
				EXPECT_NEAR(X(i, j), 1.0, 1e-10);
		}
	}
}

TEST(BackendTests, HostLevel1AndExtensionsStrided)
{
	using namespace la::host::kernel;
	constexpr auto P = la::Provider::OpenBlas;

	la::Vector<double, P> src(1500), dst(1500, 0.0);
	LinSpace(src.Data(), 1.0, 1500.0, 1500);
	Copy(dst.Data(), src.Data(), 1500);
	EXPECT_DOUBLE_EQ(dst[1499], 1500.0);
	Copy(dst.Data(), src.Data(), 11);
	EXPECT_DOUBLE_EQ(dst[10], 11.0);
	Copy(dst.Data(), src.Data(), 3);
	EXPECT_DOUBLE_EQ(dst[2], 3.0);

	la::Vector<double, P> single(1, 0.0);
	LinSpace(single.Data(), 42.0, 99.0, 1);
	EXPECT_DOUBLE_EQ(single[0], 42.0);
	la::Vector<double, P> singleStrided(2, 0.0);
	LinSpace(singleStrided.Data(), 7.0, 99.0, 1, 2);
	EXPECT_DOUBLE_EQ(singleStrided[0], 7.0);

	// Copy medium with single-vector loop (count = 6 = lanes + 2)
	Copy(dst.Data(), src.Data(), 6);
	EXPECT_DOUBLE_EQ(dst[5], 6.0);

	// EuclideanNorm on all-zero vector (unstrided & strided) + NaN-guard fallback
	la::Vector<double, P> zeroVec(4, 0.0);
	EXPECT_DOUBLE_EQ(EuclideanNorm(zeroVec.Data(), 4), 0.0);
#if !defined(__FAST_MATH__) && (!defined(__FINITE_MATH_ONLY__) || __FINITE_MATH_ONLY__ == 0)
	la::Vector<double, P> hugeZero(4, 0.0);
	hugeZero[0] = std::numeric_limits<double>::infinity();
	EXPECT_TRUE(std::isnan(EuclideanNorm(hugeZero.Data(), 4)));
#endif

	// AbsoluteSum tiers: < lanes (3), < 6*lanes (13), >= 128*lanes (600)
	la::Vector<double, P> absLarge(600, -1.0);
	EXPECT_NEAR(AbsoluteSum(absLarge.Data(), 3), 3.0, 1e-10);
	EXPECT_NEAR(AbsoluteSum(absLarge.Data(), 13), 13.0, 1e-10);
	EXPECT_NEAR(AbsoluteSum(absLarge.Data(), 600), 600.0, 1e-10);

	// Unstrided ScaledMultiplyAdd (beta == 0 and beta != 0) with count = 21 (4x + 1x + tail) & Scale
	la::Vector<double, P> smaX(21, 1.0), smaY(21, 3.0);
	ScaledMultiplyAdd(smaX.Data(), smaY.Data(), 2.0, 0.0, 21);
	EXPECT_NEAR(smaX[20], 6.0, 1e-10);
	ScaledMultiplyAdd(smaX.Data(), smaY.Data(), 1.0, 0.5, 21);
	EXPECT_NEAR(smaX[20], 6.0, 1e-10);
	Scale(smaX.Data(), 2.0, 21);
	EXPECT_NEAR(smaX[20], 12.0, 1e-10);

	// Unstrided ApplyGivensRotation with count = 20 (>= 4 * lanes)
	la::Vector<double, P> grX(20, 1.0), grY(20, 2.0);
	ApplyGivensRotation(grX.Data(), grY.Data(), 0.6, 0.8, 20);
	EXPECT_NEAR(grX[19], -1.0, 1e-10);

	// Strided AbsoluteMinimumIndex where minimum is not at index 0
	la::Vector<double, P> minStrided(4, 0.0);
	minStrided[0] = 5.0;
	minStrided[2] = 1.0;
	EXPECT_EQ(AbsoluteMinimumIndex(minStrided.Data(), 2, 2), 1);
#if !defined(__FAST_MATH__) && (!defined(__FINITE_MATH_ONLY__) || __FINITE_MATH_ONLY__ == 0)
	// NaN input exercises maxAbs == 0 guard in EuclideanNorm overflow/NaN fallback (unstrided & strided)
	la::Vector<double, P> nanVec(4, std::numeric_limits<double>::quiet_NaN());
	EXPECT_DOUBLE_EQ(EuclideanNorm(nanVec.Data(), 4), 0.0);
	EXPECT_DOUBLE_EQ(EuclideanNorm(nanVec.Data(), 2, 2), 0.0);
#endif

	constexpr std::size_t n = 21;
	constexpr std::size_t inc = 2;
	la::Vector<double, P> x(n * inc, 0.0), y(n * inc, 0.0), z(n * inc, 0.0);
	for (std::size_t i = 0; i < n; ++i)
	{
		x[i * inc] = static_cast<double>(i + 1);
		y[i * inc] = 2.0;
		z[i * inc] = 1.0;
	}
	EXPECT_NEAR(Dot(x.Data(), inc, y.Data(), inc, n), 462.0, 1e-10);
	EXPECT_NEAR(EuclideanNormSquared(x.Data(), n, inc), 3311.0, 1e-10);
	EXPECT_NEAR(EuclideanNorm(x.Data(), n, inc), std::sqrt(3311.0), 1e-10);
	la::Vector<double, P> zeros(n * inc, 0.0);
	EXPECT_DOUBLE_EQ(EuclideanNorm(zeros.Data(), n, inc), 0.0);
	EXPECT_NEAR(AbsoluteSum(x.Data(), n, inc), 231.0, 1e-10);
	EXPECT_NEAR(Sum(x.Data(), n, inc), 231.0, 1e-10);
	EXPECT_NEAR(Minimum(x.Data(), n, inc), 1.0, 1e-10);
	EXPECT_NEAR(Maximum(x.Data(), n, inc), 21.0, 1e-10);
	EXPECT_NEAR(AbsoluteMinimum(x.Data(), n, inc), 1.0, 1e-10);
	EXPECT_NEAR(AbsoluteMaximum(x.Data(), n, inc), 21.0, 1e-10);
	EXPECT_EQ(AbsoluteMinimumIndex(x.Data(), n, inc), 0);
	EXPECT_EQ(AbsoluteMaximumIndex(x.Data(), n, inc), 20);

	la::Vector<double, P> tailMax(7, 1.0);
	tailMax[6] = -99.0;
	EXPECT_EQ(AbsoluteMaximumIndex(tailMax.Data(), 7), 6);

	HadamardProduct<la::VectorOperation::Set>(z.Data(), x.Data(), y.Data(), n, inc, inc, inc);
	EXPECT_NEAR(z[2 * inc], 6.0, 1e-10);
	HadamardProduct<la::VectorOperation::Add>(z.Data(), x.Data(), y.Data(), n, inc, inc, inc);
	EXPECT_NEAR(z[2 * inc], 12.0, 1e-10);
	HadamardProduct(z.Data(), x.Data(), 0.5, n, inc, inc);
	Reciprocal(z.Data(), n, inc);
	Fill(z.Data(), 3.0, n, inc);
	EXPECT_DOUBLE_EQ(z[0], 3.0);
	Zero(z.Data(), n, inc);
	EXPECT_DOUBLE_EQ(z[0], 0.0);
	Swap(x.Data(), y.Data(), 5, inc, inc);
	Copy(z.Data(), y.Data(), 5, inc, inc);
	ScaledMultiplyAdd(z.Data(), y.Data(), 2.0, 0.0, n, inc, inc);
	ScaledMultiplyAdd(z.Data(), y.Data(), 1.0, 0.5, n, inc, inc);
	Scale(z.Data(), 2.0, n, inc);
	ApplyGivensRotation(z.Data(), y.Data(), 0.6, 0.8, n, inc, inc);

	// Unroll = 2 (120) and Unroll = 4 (300) tiers for double and float
	for (const std::size_t sz : { std::size_t { 120 }, std::size_t { 300 } })
	{
		la::Vector<double, P> vd1(sz, 1.5), vd2(sz, 2.0), vd3(sz, 0.5);
		EXPECT_NEAR(Dot(vd1.Data(), vd2.Data(), sz), 3.0 * static_cast<double>(sz), 1e-9);
		EXPECT_NEAR(EuclideanNormSquared(vd1.Data(), sz), 2.25 * static_cast<double>(sz), 1e-9);
		EXPECT_NEAR(AbsoluteSum(vd1.Data(), sz), 1.5 * static_cast<double>(sz), 1e-9);
		HadamardProduct<la::VectorOperation::Set>(vd3.Data(), vd1.Data(), vd2.Data(), sz);

		la::Vector<float, P> vf1(sz, 1.5f), vf2(sz, 2.0f), vf3(sz, 0.5f);
		EXPECT_NEAR(Dot(vf1.Data(), vf2.Data(), sz), 3.0f * static_cast<float>(sz), 1e-3f);
		EXPECT_NEAR(EuclideanNormSquared(vf1.Data(), sz), 2.25f * static_cast<float>(sz), 1e-3f);
		EXPECT_NEAR(AbsoluteSum(vf1.Data(), sz), 1.5f * static_cast<float>(sz), 1e-3f);
		HadamardProduct<la::VectorOperation::Add>(vf3.Data(), vf1.Data(), vf2.Data(), sz);
	}

	// la::Zero for ColumnWiseMatrix and RowWiseMatrix (contiguous and non-contiguous SubMatrix)
	la::ColumnWiseMatrix<double, P> zCol(3, 4, 5.0);
	la::DenseMatrixView<double, P, la::MatrixLayout::ColumnMajor> zColSub(zCol.Data(), 2, 2, zCol.RowStride(), zCol.ColStride() + 1);
	la::Zero(zColSub);
	EXPECT_DOUBLE_EQ(zCol(0, 0), 0.0);
	EXPECT_DOUBLE_EQ(zCol(2, 3), 5.0);
	la::Zero(zCol);
	EXPECT_DOUBLE_EQ(zCol(2, 3), 0.0);
	la::RowWiseMatrix<double, P> zRow(3, 4, 5.0);
	la::DenseMatrixView<double, P, la::MatrixLayout::RowMajor> zRowSub(zRow.Data(), 2, 2, zRow.RowStride() + 1, zRow.ColStride());
	la::Zero(zRowSub);
	EXPECT_DOUBLE_EQ(zRow(0, 0), 0.0);
	EXPECT_DOUBLE_EQ(zRow(2, 3), 5.0);
	la::Zero(zRow);
	EXPECT_DOUBLE_EQ(zRow(2, 3), 0.0);

#if !defined(__FAST_MATH__) && (!defined(__FINITE_MATH_ONLY__) || __FINITE_MATH_ONLY__ == 0)
	// EuclideanNorm overflow-rescaling path (unstrided & strided)
	la::Vector<double, P> huge(4, 1e200);
	EXPECT_NEAR(EuclideanNorm(huge.Data(), 2), std::sqrt(2.0) * 1e200, 1e190);
	EXPECT_NEAR(EuclideanNorm(huge.Data(), 2, 2), std::sqrt(2.0) * 1e200, 1e190);
#endif
}

TEST(BackendTests, HostLevel2GemvAxpyAndDot)
{
	using namespace la::host::kernel;
	constexpr auto P = la::Provider::OpenBlas;

	// runLength = 61 = 32 + 16 + 8 + 4 + 1 hits Tile<8,1>, <4,2>, <2,4>, <1,8>, and MaskedRow<8>
	constexpr std::size_t M = 61;
	constexpr std::size_t N = 11;
	la::ColumnWiseMatrix<double, P> A(M, N, 1.0);
	la::Vector<double, P> x(N, 2.0), y(M, 3.0);
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::NoOp>(y.Data(), A.Data(), x.Data(), A.Rows(), A.Cols(), A.RowStride(), A.ColStride(), 1.5, 0.0);
	EXPECT_NEAR(y[0], 33.0, 1e-10);
	EXPECT_NEAR(y[60], 33.0, 1e-10);
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::NoOp>(y.Data(), A.Data(), x.Data(), A.Rows(), A.Cols(), A.RowStride(), A.ColStride(), 1.0, 0.5);
	EXPECT_NEAR(y[0], 38.5, 1e-10);

	la::ColumnWiseMatrix<double, P> Ashort(2, 3, 1.0);
	la::Vector<double, P> xShort(3, 2.0), yShort(2, 5.0);
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::NoOp>(yShort.Data(), Ashort.Data(), xShort.Data(), Ashort.Rows(), Ashort.Cols(), Ashort.RowStride(),
																					Ashort.ColStride(), 1.0, 0.0);
	EXPECT_NEAR(yShort[0], 6.0, 1e-10);
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::NoOp>(yShort.Data(), Ashort.Data(), xShort.Data(), Ashort.Rows(), Ashort.Cols(), Ashort.RowStride(),
																					Ashort.ColStride(), 1.0, 2.0);
	EXPECT_NEAR(yShort[0], 18.0, 1e-10);
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::NoOp>(yShort.Data(), Ashort.Data(), xShort.Data(), Ashort.Rows(), Ashort.Cols(), Ashort.RowStride(),
																					Ashort.ColStride(), 1.0, 1.0);
	EXPECT_NEAR(yShort[0], 24.0, 1e-10);

	la::Vector<double, P> yDot(N, 1.0), xDot(M, 1.0);
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::Transpose>(yDot.Data(), A.Data(), xDot.Data(), A.Rows(), A.Cols(), A.RowStride(), A.ColStride(), 2.0,
																						 0.0);
	EXPECT_NEAR(yDot[0], 122.0, 1e-10);
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::Transpose>(yDot.Data(), A.Data(), xDot.Data(), A.Rows(), A.Cols(), A.RowStride(), A.ColStride(), 1.0,
																						 0.5);
	EXPECT_NEAR(yDot[0], 122.0, 1e-10);

	std::array<double, 8 * 5> aStat {};
	aStat.fill(1.0);
	std::array<double, 5> xStat { 1.0, 1.0, 1.0, 1.0, 1.0 };
	std::array<double, 8> yStat {};
	yStat.fill(2.0);
	la::host::kernel::detail::GemvAxpyStatic<8, 4, 8>(yStat.data(), aStat.data(), xStat.data(), 1.0, 0.0);
	EXPECT_NEAR(yStat[0], 4.0, 1e-10);
	la::host::kernel::detail::GemvAxpyStatic<5, 5, 5>(yStat.data(), aStat.data(), xStat.data(), 1.0, 0.5);
	EXPECT_NEAR(yStat[0], 7.0, 1e-10);

	// Strided GemvAxpy (incY = 2)
	la::Vector<double, P> yStridedBuf(4, 1.0);
	la::VectorView<double, P> yStrided(yStridedBuf.Data(), 2, 2);
	la::host::kernel::Dot<la::MatrixLayout::ColumnMajor, la::MatrixOperation::NoOp>(yStrided.Data(), Ashort.Data(), xShort.Data(), Ashort.Rows(), Ashort.Cols(), Ashort.RowStride(),
																					Ashort.ColStride(), 1.0, 0.0, yStrided.Stride(), xShort.Stride());
	EXPECT_NEAR(yStrided[0], 6.0, 1e-10);
}

TEST(BackendTests, HostTridiagonalMultiRhsAndRowWise)
{
	using namespace la::host::kernel;
	constexpr auto P = la::Provider::OpenBlas;

	// M = 22 exercises Forward/BackwardSubstitution remainder loops, unrolled MultiplyEqual, and ragged Transpose tail
	constexpr std::size_t M = 22;
	la::Vector<double, P> lower(M, -1.0), diag(M, 4.0), upper(M, -1.0);
	lower[0] = 0.0;
	upper[M - 1] = 0.0;
	la::TridiagonalMatrix<double, P> T(lower, diag, upper);

	la::Vector<double, P> x1(M, 1.0), x1Scalar(M, 1.0);
	DotEqual(x1.Data(), lower.Data(), diag.Data(), upper.Data(), M);
	la::host::kernel::detail::DotEqualScalar(x1Scalar.Data(), lower.Data(), diag.Data(), upper.Data(), M);
	EXPECT_NEAR(x1[0], 3.0, 1e-10);
	EXPECT_NEAR(x1Scalar[0], 3.0, 1e-10);
	for (std::size_t i = 1; i + 1 < M; ++i)
	{
		EXPECT_NEAR(x1[i], 2.0, 1e-10);
		EXPECT_NEAR(x1Scalar[i], 2.0, 1e-10);
	}
	EXPECT_NEAR(x1[M - 1], 3.0, 1e-10);
	EXPECT_NEAR(x1Scalar[M - 1], 3.0, 1e-10);

	constexpr std::size_t nCols = 17;
	la::RowWiseMatrix<double, P> Xrow(M, nCols, 1.0), OutRow(M, nCols, 0.0);
	MultiplyRowWise(OutRow.Data(), Xrow.Data(), lower.Data(), diag.Data(), upper.Data(), M, nCols, nCols, nCols, nCols);
	MultiplyEqualRowWise(Xrow.Data(), lower.Data(), diag.Data(), upper.Data(), M, nCols, nCols, nCols);
	EXPECT_NEAR(Xrow(0, 0), OutRow(0, 0), 1e-10);

	la::ColumnWiseMatrix<double, P> Bcol(M, nCols, 1.0), Xcol(M, nCols, 0.0);
	Multiply(Xcol.Data(), Xcol.LeadingDimension(), Bcol.Data(), Bcol.LeadingDimension(), nCols, lower.Data(), diag.Data(), upper.Data(), M);
	la::TridiagonalSolver<double, P> triSolver(T);
	triSolver.Factor();
	EXPECT_TRUE(triSolver.Solve(Xcol));
	for (std::size_t j = 0; j < nCols; ++j)
	{
		for (std::size_t i = 0; i < M; ++i)
			EXPECT_NEAR(Xcol(i, j), 1.0, 1e-10);
	}
	la::ColumnWiseMatrix<double, P> Xout(M, nCols, 0.0);
	Multiply(Xcol.Data(), Xcol.LeadingDimension(), Bcol.Data(), Bcol.LeadingDimension(), nCols, lower.Data(), diag.Data(), upper.Data(), M);
	EXPECT_TRUE(triSolver.Solve(Xout, Xcol));
	EXPECT_NEAR(Xout(0, 0), 1.0, 1e-10);

	// Direct scalar tridiagonal Level3 helpers (Add = false and Add = true) & MultiplyEqual unrolled
	la::Vector<double, P> s1(M, 1.0), s2(M, 0.0);
	std::array<double* __restrict, 1> sOut { s2.Data() };
	std::array<const double* __restrict, 1> sIn { s1.Data() };
	la::host::kernel::detail::MultiplyScalar<false>(sOut, sIn, lower.Data(), diag.Data(), upper.Data(), M);
	la::host::kernel::detail::MultiplyScalar<true>(sOut, sIn, lower.Data(), diag.Data(), upper.Data(), M);
	EXPECT_NEAR(s2[0], 6.0, 1e-10);
	la::host::kernel::detail::MultiplyEqualScalar(sOut, lower.Data(), diag.Data(), upper.Data(), M);
	EXPECT_NEAR(s2[0], 20.0, 1e-10);
	la::MultiplyEqual(Bcol, T);
	EXPECT_NEAR(Bcol(0, 0), 3.0, 1e-10);

	la::Vector<double, P> lFact(lower), dFact(diag), uFact(upper);
	Factor(lFact.Data(), dFact.Data(), uFact.Data(), M);
	la::Vector<double, P> xf(M, 2.0), bf(M, 2.0), xfOut(M, 0.0);
	FusedMultiplySolveScalar(xf.Data(), lower.Data(), diag.Data(), upper.Data(), lFact.Data(), dFact.Data(), uFact.Data(), M);
	FusedMultiplySolveScalar(xfOut.Data(), bf.Data(), lower.Data(), diag.Data(), upper.Data(), lFact.Data(), dFact.Data(), uFact.Data(), M);
	for (std::size_t i = 0; i < M; ++i)
	{
		EXPECT_NEAR(xf[i], 2.0, 1e-10);
		EXPECT_NEAR(xfOut[i], 2.0, 1e-10);
	}
}

TEST(BackendTests, HostLapackLqAndTriangularSolves)
{
	using namespace la::host::kernel;
	constexpr auto P = la::Provider::OpenBlas;

	la::ColumnWiseMatrix<double, P> LqA(3, 5, 0.0);
	for (std::size_t i = 0; i < 3; ++i)
		LqA(i, i) = 2.0;
	LqA(0, 3) = 1.0;
	LqA(1, 4) = 1.0;
	la::ColumnWiseMatrix<double, P> bLq(5, 1, 0.0);
	bLq(0, 0) = 2.0;
	bLq(1, 0) = 2.0;
	bLq(2, 0) = 2.0;
	EXPECT_TRUE(qr::Solve(bLq.Data(), LqA.Data(), LqA.Rows(), LqA.Cols(), bLq.Cols(), LqA.LeadingDimension(), bLq.LeadingDimension()));
	EXPECT_NEAR(bLq(2, 0), 1.0, 1e-10);

	la::ColumnWiseMatrix<double, P> U(3, 3, 0.0);
	U(0, 0) = 2.0;
	U(0, 1) = 1.0;
	U(1, 1) = 2.0;
	U(2, 2) = 2.0;
	la::Vector<double, P> ux(3, 2.0);
	la::host::kernel::detail::UpperSolve(ux.Data(), U.Data(), 3, U.LeadingDimension());
	EXPECT_NEAR(ux[2], 1.0, 1e-10);
	la::host::kernel::detail::UpperTransposeSolve(ux.Data(), U.Data(), 3, U.LeadingDimension());
	la::host::kernel::detail::LowerTransposeSolve<la::DiagonalType::NonUnit>(ux.Data(), U.Data(), 3, U.LeadingDimension());
	EXPECT_GT(la::host::kernel::InfinityNorm(U.Data(), 9), 0.0);
}

TEST(BackendTests, HostLapackInfinityNormSizes)
{
	constexpr auto P = HostProvider();
	la::Vector<double, P> infLarge(601, -2.5);
	EXPECT_DOUBLE_EQ(la::host::kernel::InfinityNorm(infLarge.Data(), 3), 2.5);
	EXPECT_DOUBLE_EQ(la::host::kernel::InfinityNorm(infLarge.Data(), 30), 2.5);
	EXPECT_DOUBLE_EQ(la::host::kernel::InfinityNorm(infLarge.Data(), 601), 2.5);
}

TEST(BackendTests, HostLapackSingularKernelErrorPaths)
{
	constexpr auto P = HostProvider();
	using namespace la::host::kernel;

	la::ColumnWiseMatrix<double, P> singular(2, 2, 0.0);
	la::ColumnWiseMatrix<double, P> rhs(2, 1, 1.0);
	EXPECT_FALSE(qr::Solve(rhs.Data(), singular.Data(), singular.Rows(), singular.Cols(), rhs.Cols(), singular.LeadingDimension(), rhs.LeadingDimension()));
	EXPECT_FALSE(chol::Factor(singular.Data(), singular.Rows(), singular.LeadingDimension()));
	la::ColumnWiseMatrix<double, P> pivotA(2, 2, 0.0);
	pivotA(0, 0) = 0.0;
	pivotA(1, 0) = 2.0;
	pivotA(0, 1) = 1.0;
	pivotA(1, 1) = 1.0;
	la::Vector<int, P> pivotP(2, 0);
	la::ColumnWiseMatrix<double, P> pivotRhs(2, 1, 1.0);
	EXPECT_TRUE(plu::Factor(pivotA.Data(), pivotP.Data(), pivotA.Rows(), pivotA.LeadingDimension()));
	EXPECT_TRUE(plu::Solve(pivotRhs.Data(), pivotA.Data(), pivotP.Data(), pivotA.Rows(), pivotRhs.Cols(), pivotA.LeadingDimension(), pivotRhs.LeadingDimension()));
	EXPECT_NEAR(pivotRhs(0, 0), 0.0, 1e-10);
	EXPECT_NEAR(pivotRhs(1, 0), 1.0, 1e-10);
}

TEST(BackendTests, HostLapackWideSingularQrErrorPath)
{
	constexpr auto P = HostProvider();
	using namespace la::host::kernel;

	la::ColumnWiseMatrix<double, P> wideSingular(2, 3, 0.0);
	la::ColumnWiseMatrix<double, P> wideSingularRhs(3, 1, 1.0);
	EXPECT_FALSE(qr::Solve(wideSingularRhs.Data(), wideSingular.Data(), wideSingular.Rows(), wideSingular.Cols(), wideSingularRhs.Cols(), wideSingular.LeadingDimension(),
						   wideSingularRhs.LeadingDimension()));
}

TEST(BackendTests, HostLapackSingularSolverErrorPaths)
{
	constexpr auto P = HostProvider();

	la::ColumnWiseMatrix<double, P> singular(2, 2, 0.0);
	la::ColumnWiseMatrix<double, P> rhs(2, 1, 1.0);
	la::PluSolver<std::dynamic_extent, double, P> pluBad(singular);
	EXPECT_FALSE(pluBad.Solve(rhs));
	la::QrSolver<std::dynamic_extent, double, P> qrBad(singular);
	EXPECT_FALSE(qrBad.Solve(rhs));
	la::CholeskySolver<std::dynamic_extent, double, P> cholBad(singular);
	EXPECT_FALSE(cholBad.Solve(rhs));
	la::SvdSolver<std::dynamic_extent, std::dynamic_extent, double, P> svdBad(singular);
	EXPECT_TRUE(svdBad.Solve(rhs));
	la::LeastSquaresSolver lsBad(singular);
	EXPECT_TRUE(lsBad.Solve(rhs, rhs, true));
	EXPECT_FALSE(lsBad.Solve(rhs, rhs, true));
}

TEST(BackendTests, HostLapackWideSvdAndDampedLeastSquares)
{
	constexpr auto P = HostProvider();
	using namespace la::host::kernel;

	// Wide matrix SVD hits isTransposed == true in SvdDriver
	la::ColumnWiseMatrix<double, P> wideSvd(2, 3, 0.0);
	wideSvd(0, 0) = 2.0;
	wideSvd(1, 1) = 4.0;
	la::Vector<double, P> wideSigma(2, 0.0);
	la::ColumnWiseMatrix<double, P> wideRhs(3, 1, 0.0);
	wideRhs(0, 0) = 2.0;
	wideRhs(1, 0) = 4.0;
	EXPECT_TRUE(svd::Solve(wideRhs.Data(), wideSvd.Data(), wideSigma.Data(), wideSvd.Rows(), wideSvd.Cols(), wideRhs.Cols(), wideSvd.LeadingDimension(),
						   wideRhs.LeadingDimension(), 1e-12));

	la::ColumnWiseMatrix<double, P> diag2(2, 2, 0.0);
	diag2(0, 0) = 2.0;
	diag2(1, 1) = 4.0;
	la::Vector<double, P> sigma(2, 0.0);
	la::ColumnWiseMatrix<double, P> rhs2(2, 1, 4.0);
	EXPECT_TRUE(la::svd::Solve(rhs2, diag2, sigma, 1e-12));

	// DampedLeastSquaresSolver norm-downdate cancellation recomputation
	la::ColumnWiseMatrix<double, P> nearlyCollinear(3, 2, 1.0);
	nearlyCollinear(1, 1) = 1.0 + 1e-8;
	nearlyCollinear(2, 1) = 1.0 - 1e-8;
	la::Vector<double, P> bCol(3, 1.0);
	la::DampedLeastSquaresSolver<std::dynamic_extent, double, P> dls(3, 2);
	dls.Factor(nearlyCollinear, bCol);
}

TEST(BackendTests, HostTridiagonalBlasLevel3MultiplyAndFma)
{
	constexpr auto P = la::Provider::OpenBlas;
	constexpr std::size_t M = 10;
	constexpr std::size_t nCols = 5;

	la::Vector<double, P> lower(M, -1.0), diag(M, 4.0), upper(M, -1.0);
	lower[0] = 0.0;
	upper[M - 1] = 0.0;
	la::TridiagonalMatrix<double, P> T(lower, diag, upper);

	la::ColumnWiseMatrix<double, P> Bcol(M, nCols, 1.0), Ccol(M, nCols, 0.0);
	la::Multiply(Ccol, T, Bcol);
	EXPECT_NEAR(Ccol(0, 0), 3.0, 1e-10);
	EXPECT_NEAR(Ccol(1, 4), 2.0, 1e-10);
	la::FusedMultiplyAdd(Ccol, T, Bcol);
	EXPECT_NEAR(Ccol(0, 0), 6.0, 1e-10);
	EXPECT_NEAR(Ccol(1, 4), 4.0, 1e-10);
	la::MultiplyEqual(Bcol, T);
	EXPECT_NEAR(Bcol(0, 0), 3.0, 1e-10);
	EXPECT_NEAR(Bcol(1, 4), 2.0, 1e-10);

	// M = 22 exercises vectorized FusedMultiplyAdd (MultiplyVectorized<true>) across unrolled blocks
	constexpr std::size_t M22 = 22;
	la::Vector<double, P> l22(M22, -1.0), d22(M22, 4.0), u22(M22, -1.0);
	l22[0] = 0.0;
	u22[M22 - 1] = 0.0;
	la::TridiagonalMatrix<double, P> T22(l22, d22, u22);
	la::ColumnWiseMatrix<double, P> B22(M22, 5, 1.0), C22(M22, 5, 1.0);
	la::FusedMultiplyAdd(C22, T22, B22);
	EXPECT_NEAR(C22(0, 0), 4.0, 1e-10);
	EXPECT_NEAR(C22(1, 4), 3.0, 1e-10);
	la::host::kernel::MultiplyEqual(B22.Data(), B22.LeadingDimension(), 5, l22.Data(), d22.Data(), u22.Data(), M22);
	EXPECT_NEAR(B22(0, 0), 3.0, 1e-10);

	// M = 20 exercises ragged tail in MultiplyVectorized (1 + 2*4 + 2*4 = 17 < 19)
	constexpr std::size_t M20 = 20;
	la::Vector<double, P> l20(M20, -1.0), d20(M20, 4.0), u20(M20, -1.0);
	l20[0] = 0.0;
	u20[M20 - 1] = 0.0;
	la::TridiagonalMatrix<double, P> T20(l20, d20, u20);
	la::ColumnWiseMatrix<double, P> B20(M20, 5, 1.0), C20(M20, 5, 1.0);
	la::FusedMultiplyAdd(C20, T20, B20);
	EXPECT_NEAR(C20(18, 0), 3.0, 1e-10);
	la::Multiply(C20, T20, B20);
	EXPECT_NEAR(C20(18, 0), 2.0, 1e-10);

	la::RowWiseMatrix<double, P> Brow(M, nCols, 1.0), Crow(M, nCols, 0.0);
	la::Multiply(Crow, T, Brow);
	EXPECT_NEAR(Crow(0, 0), 3.0, 1e-10);
	EXPECT_NEAR(Crow(1, 4), 2.0, 1e-10);
	la::FusedMultiplyAdd(Crow, T, Brow);
	EXPECT_NEAR(Crow(0, 0), 6.0, 1e-10);
	EXPECT_NEAR(Crow(1, 4), 4.0, 1e-10);
	la::MultiplyEqual(Brow, T);
	EXPECT_NEAR(Brow(0, 0), 3.0, 1e-10);
	EXPECT_NEAR(Brow(1, 4), 2.0, 1e-10);
}
