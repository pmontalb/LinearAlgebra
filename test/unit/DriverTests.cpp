#include "LinearAlgebra.h"
#include "Dense/Enums/LinearSystemSolverType.h"

#include "IgnoreWarning.h"
__START_IGNORING_WARNINGS__
#include <gtest/gtest.h>
__STOP_IGNORING_WARNINGS__

#include <array>
#include <cstddef>
#include <sstream>
#include <vector>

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
	la::Matrix<RealT, HostProvider()> MakeDiagonallyDominant(const std::size_t n)
	{
		la::Matrix<RealT, HostProvider()> A(n, n);
		for (std::size_t c = 0; c < n; ++c)
		{
			for (std::size_t r = 0; r < n; ++r)
				A(r, c) = (r == c) ? static_cast<RealT>(n + 10) : static_cast<RealT>((r + c) % 3) * RealT { 0.05 };
		}
		return A;
	}

	template<typename RealT>
	la::Matrix<RealT, HostProvider()> MakeSpd(const std::size_t n)
	{
		la::Matrix<RealT, HostProvider()> A(n, n);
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
// Lapack/Lapack.h large-matrix LAPACKE dispatch (> 64, > 128, > 256)
// ----------------------------------------------------------------------------

TEST(DriverTests, LapackPluLargeDispatch)
{
	constexpr auto P = HostProvider();
	constexpr std::size_t n = 70;	 // > 64 triggers host::lapacke::plu::Factor
	auto A = MakeDiagonallyDominant<double>(n);
	const auto ACopy = A;
	la::Vector<int, P> piv(n);
	ASSERT_TRUE(la::plu::Factor(A, piv));

	la::Matrix<double, P> B(n, 1);
	B.Fill(1.0);
	ASSERT_TRUE(la::plu::Solve(B, A, piv));

	la::Matrix<double, P> Check(n, 1);
	la::host::cblas::Multiply(Check, ACopy, B);
	for (std::size_t r = 0; r < n; ++r)
		EXPECT_NEAR(Check(r, 0), 1.0, 1e-8);
}

TEST(DriverTests, LapackCholeskyLargeDispatch)
{
	constexpr auto P = HostProvider();
	constexpr std::size_t n = 132;	  // > 128 triggers host::lapacke::chol::Factor
	auto A = MakeSpd<double>(n);
	const auto ACopy = A;
	ASSERT_TRUE(la::chol::Factor(A));

	la::Matrix<double, P> B(n, 1);
	B.Fill(1.0);
	ASSERT_TRUE(la::chol::Solve(B, A));

	la::Matrix<double, P> Check(n, 1);
	la::host::cblas::Multiply(Check, ACopy, B);
	for (std::size_t r = 0; r < n; ++r)
		EXPECT_NEAR(Check(r, 0), 1.0, 1e-8);
}

TEST(DriverTests, LapackQrLargeDispatch)
{
	constexpr auto P = HostProvider();
	constexpr std::size_t n = 70;	 // > 64 triggers host::lapacke::qr::Factor
	auto A = MakeDiagonallyDominant<double>(n);
	const auto ACopy = A;
	la::Vector<double, P> tau(n);
	ASSERT_TRUE(la::qr::Factor(A, tau));

	la::Matrix<double, P> B(n, 1);
	B.Fill(1.0);
	ASSERT_TRUE(la::qr::Solve(B, A, tau));

	la::Matrix<double, P> Check(n, 1);
	la::host::cblas::Multiply(Check, ACopy, B);
	for (std::size_t r = 0; r < n; ++r)
		EXPECT_NEAR(Check(r, 0), 1.0, 1e-8);
}

TEST(DriverTests, LapackSvdLargeDispatch)
{
	constexpr auto P = HostProvider();
	constexpr std::size_t n = 260;	  // > 256 triggers host::lapacke::svd::Factor
	auto A = MakeDiagonallyDominant<double>(n);
	la::Vector<double, P> sigma(n);
	la::Matrix<double, P> U(n, n);
	la::Matrix<double, P> VT(n, n);
	ASSERT_TRUE(la::svd::Factor(A, sigma, U, VT));
	EXPECT_GT(sigma[0], 0.0);
}

// ----------------------------------------------------------------------------
// Solvers/*
// ----------------------------------------------------------------------------

TEST(DriverTests, PluSolver)
{
	constexpr auto P = HostProvider();
	auto A = MakeDiagonallyDominant<double>(4);
	la::PluSolver<la::Dynamic, double, P> solver;
	ASSERT_TRUE(solver.Factor(A));
	ASSERT_TRUE(solver.Factor(A));

	la::Matrix<double, P> b(4, 1);
	b.Fill(1.0);
	la::Matrix<double, P> x(4, 1);
	ASSERT_TRUE(solver.Solve(x, b));
	const auto check = A * x;
	for (std::size_t r = 0; r < 4; ++r)
		EXPECT_NEAR(check(r, 0), 1.0, 1e-10);
}

TEST(DriverTests, QrSolver)
{
	constexpr auto P = HostProvider();
	auto A = MakeDiagonallyDominant<double>(4);
	la::QrSolver<la::Dynamic, double, P> solver;
	ASSERT_TRUE(solver.Factor(A));
	ASSERT_TRUE(solver.Factor(A));

	la::Matrix<double, P> b(4, 1);
	b.Fill(1.0);
	la::Matrix<double, P> x(4, 1);
	ASSERT_TRUE(solver.Solve(x, b));
	const auto check = A * x;
	for (std::size_t r = 0; r < 4; ++r)
		EXPECT_NEAR(check(r, 0), 1.0, 1e-10);
}

TEST(DriverTests, TridiagonalSolver)
{
	constexpr auto P = HostProvider();
	using tdm = la::TridiagonalMatrix<double, P>;
	std::vector<typename tdm::Row> rows;
	rows.emplace_back(0.0, 4.0, -1.0);
	rows.emplace_back(-1.0, 4.0, -1.0);
	rows.emplace_back(-1.0, 4.0, -1.0);
	rows.emplace_back(-1.0, 4.0, 0.0);
	const tdm T(rows);
	const auto TDense = T.AsDense();

	la::Matrix<double, P> b(4, 4);
	for (std::size_t c = 0; c < 4; ++c)
	{
		b(0, c) = 3.0;
		b(1, c) = 2.0;
		b(2, c) = 2.0;
		b(3, c) = 3.0;
	}

	la::TridiagonalSolver<double, P> solver;
	ASSERT_TRUE(solver.Factor(T));
	la::Matrix<double, P> xt(4, 4);
	ASSERT_TRUE(solver.Solve(xt, b));
	auto residual = TDense * xt;
	residual -= b;
	EXPECT_LT(residual.AbsoluteMaximum(), 1e-10);
}

TEST(DriverTests, VectorMatrixTensorLifecycleCoverage)
{
	constexpr auto P = HostProvider();

	// Vector move ctor, self-copy, resize-copy, self-move
	la::Vector<double, P> v1(3);
	v1.Fill(2.0);
	la::Vector<double, P> vMoved(std::move(v1));
	EXPECT_EQ(vMoved.Size(), 3u);
	auto& vAlias = vMoved;
	vMoved = vAlias;
	la::Vector<double, P> vBigger(5);
	vBigger.Fill(7.0);
	vMoved = vBigger;
	EXPECT_EQ(vMoved.Size(), 5u);
	EXPECT_DOUBLE_EQ(vMoved[4], 7.0);
	vMoved = std::move(vAlias);
	EXPECT_EQ(vMoved.Size(), 5u);

	// Matrix self-copy, resize-copy, self-move, cross-expression resize-copy
	la::Matrix<double, P> m1(2, 2);
	m1.Fill(1.0);
	auto& mAlias = m1;
	m1 = mAlias;
	la::Matrix<double, P> mBigger(3, 4);
	mBigger.Fill(5.0);
	m1 = mBigger;
	EXPECT_EQ(m1.Rows(), 3u);
	EXPECT_EQ(m1.Cols(), 4u);
	m1 = std::move(mAlias);
	EXPECT_DOUBLE_EQ(m1(2, 3), 5.0);
	la::RowWiseMatrix<double, P> rm(2, 3);
	rm.Fill(9.0);
	m1 = rm;
	EXPECT_EQ(m1.Rows(), 2u);
	EXPECT_EQ(m1.Cols(), 3u);
	EXPECT_DOUBLE_EQ(m1(1, 2), 9.0);

	// Tensor cross-expression ctor & self-move
	la::Tensor<double, P> t1(2, 2, 2);
	t1.Fill(3.0);
	la::Tensor<double, P> tFromView(t1.SubTensor(0, 2, 0, 2, 0, 2));
	EXPECT_DOUBLE_EQ(tFromView(1, 1, 1), 3.0);
	auto& tAlias = t1;
	t1 = std::move(tAlias);
	EXPECT_DOUBLE_EQ(t1(0, 0, 0), 3.0);
}

TEST(DriverTests, VectorBaseEmptyStridedAndPadded)
{
	constexpr auto P = HostProvider();

	// Empty vector early-return paths
	la::Vector<double, P> v0(0);
	EXPECT_TRUE(v0.Get().empty());
	v0.CopyFrom(v0);
	v0.CopyFrom(std::vector<double> {});
	v0.Fill(1.0);
	v0.ZeroPadding();
	v0.Reciprocal();
	v0.LinSpace(0.0, 1.0);
	v0.RandomUniform(1);
	v0.RandomGaussian(1);
	v0.RandomShuffle(1);

	// Strided VectorView (Stride > 1)
	la::Matrix<double, P> mat(3, 4);
	mat.Fill(1.0);
	auto rowView = mat.Row(0);
	auto sub = rowView.SubVector(1, 2);
	EXPECT_EQ(sub.Size(), 2u);
	EXPECT_EQ(rowView.Get().size(), 4u);

	la::Vector<double, P> src(4);
	src.LinSpace(1.0, 4.0);
	rowView.CopyFrom(src);
	rowView.CopyFrom(std::vector<double> { 2.0, 4.0, 6.0, 8.0 });
	rowView.Reciprocal();
	rowView.LinSpace(1.0, 4.0);
	rowView.RandomUniform(42);
	rowView.RandomGaussian(42);
	rowView.RandomShuffle(42);
	rowView.Fill(3.0);
	rowView += src;
	rowView -= src;
	rowView *= 2.0;
	rowView *= 0.5;
	EXPECT_NEAR(rowView[0], 3.0, 1e-10);

	// Padded static vector ZeroPadding()
	la::Vector<double, P, 3, 4> vp;
	vp.Fill(1.0);
	vp.ZeroPadding();
	EXPECT_DOUBLE_EQ(vp[2], 1.0);
}

TEST(DriverTests, MatrixBaseEmptyNonContiguousAndPadded)
{
	constexpr auto P = HostProvider();

	// Empty matrix early-return paths
	la::Matrix<double, P> m0(0, 0);
	EXPECT_TRUE(m0.Get().empty());
	m0.CopyFrom(m0);
	m0.CopyFrom(std::vector<double> {});
	m0.Fill(1.0);
	m0.ZeroPadding();
	m0.LinSpace(0.0, 1.0);
	m0.RandomUniform(1);
	m0.RandomGaussian(1);

	// Non-contiguous ColumnMajor and RowMajor MatrixViews
	la::Matrix<double, P> cm(4, 4);
	cm.Fill(1.0);
	auto cmSub = cm.SubMatrix(0, 2, 0, 2);
	EXPECT_EQ(cmSub.Get().size(), 4u);
	cmSub.CopyFrom(std::vector<double> { 1.0, 2.0, 3.0, 4.0 });
	cmSub.Fill(5.0);
	cmSub.LinSpace(1.0, 4.0);
	EXPECT_DOUBLE_EQ(cmSub(0, 0), 1.0);

	la::RowWiseMatrix<double, P> rm(4, 4);
	rm.Fill(1.0);
	auto rmSub = rm.SubMatrix(0, 2, 0, 2);
	rmSub.Fill(6.0);
	rmSub.LinSpace(1.0, 4.0);
	EXPECT_DOUBLE_EQ(rmSub(0, 0), 1.0);

	// Padded static matrix ZeroPadding()
	la::Matrix<double, P, 2, 2, 4, 4> mp;
	mp.Fill(1.0);
	mp.ZeroPadding();
	EXPECT_DOUBLE_EQ(mp(1, 1), 1.0);
}

TEST(DriverTests, TensorBaseEmptyNonContiguousAndPadded)
{
	constexpr auto P = HostProvider();

	// Empty tensor early-return paths
	la::Tensor<double, P> t0(0, 0, 0);
	EXPECT_TRUE(t0.Get().empty());
	t0.CopyFrom(t0);
	t0.CopyFrom(std::vector<double> {});
	t0.Fill(1.0);
	t0.ZeroPadding();
	t0.LinSpace(0.0, 1.0);

	// Non-contiguous TensorView
	la::Tensor<double, P> t(4, 4, 4);
	t.Fill(1.0);
	auto tSub = t.SubTensor(0, 2, 0, 2, 0, 2);
	auto tSub2 = t.SubTensor(2, 2, 2, 2, 2, 2);
	EXPECT_EQ(tSub.Get().size(), 8u);
	tSub2.Fill(2.0);
	tSub.CopyFrom(tSub2);
	tSub.CopyFrom(std::vector<double>(8, 3.0));
	tSub.Fill(4.0);
	tSub.LinSpace(1.0, 8.0);
	EXPECT_DOUBLE_EQ(tSub(0, 0, 0), 1.0);

	// Padded static tensor ZeroPadding()
	la::Tensor<double, P, la::TensorLayout::RowColSlice, 2, 2, 2, 4, 4, 4> tp;
	tp.Fill(1.0);
	tp.ZeroPadding();
	EXPECT_DOUBLE_EQ(tp(1, 1, 1), 1.0);
}

TEST(DriverTests, TridiagonalMatrixTranspose)
{
	constexpr auto P = HostProvider();
	using tdm = la::TridiagonalMatrix<double, P>;

	const tdm empty;
	EXPECT_EQ(empty.Transpose().Rows(), 0u);
	tdm emptyOut;
	empty.Transpose(emptyOut);

	std::vector<typename tdm::Row> rows;
	rows.emplace_back(0.0, 1.0, 2.0);
	rows.emplace_back(3.0, 4.0, 5.0);
	rows.emplace_back(6.0, 7.0, 0.0);
	const tdm T(rows);
	const auto Tt = T.Transpose();
	const auto denseT = T.AsDense().Transpose();
	const auto got = Tt.Get();
	const auto expected = denseT.Get();
	ASSERT_EQ(got.size(), expected.size());
	for (std::size_t i = 0; i < got.size(); ++i)
		EXPECT_DOUBLE_EQ(got[i], expected[i]);

	// TridiagonalMatrix & StridedTridiagonalMatrices Npy++ serialization + operator<<
	{
		const auto tmpTri = std::filesystem::temp_directory_path() / "la_test_tridiag.npz";
		T.ToBinaryFile(tmpTri);
		tdm tLoaded;
		tLoaded.FromBinaryFile(tmpTri);
		EXPECT_EQ(tLoaded.Get(), T.Get());
		std::ostringstream triOss;
		triOss << tLoaded;
		EXPECT_FALSE(triOss.str().empty());

		la::StridedTridiagonalMatrices<double, P> coll(T.Rows(), 2);
		coll.SetMatrix(T, 0);
		coll.SetMatrix(Tt, 1);
		std::ostringstream collOss;
		collOss << coll;
		EXPECT_FALSE(collOss.str().empty());

		const auto tmpColl = std::filesystem::temp_directory_path() / "la_test_tridiag_coll.npz";
		coll.ToBinaryFile(tmpColl);
		la::StridedTridiagonalMatrices<double, P> collLoaded;
		collLoaded.FromBinaryFile(tmpColl);
		EXPECT_EQ(collLoaded.Rows(), coll.Rows());
		EXPECT_EQ(collLoaded.Matrices(), coll.Matrices());
		EXPECT_EQ(collLoaded.GetMatrix(0).Get(), T.Get());
		EXPECT_EQ(collLoaded.GetMatrix(1).Get(), Tt.Get());

		std::filesystem::remove(tmpTri);
		std::filesystem::remove(tmpColl);
	}
}

TEST(DriverTests, VectorViewNonContiguousArithmeticAndReductions)
{
	constexpr auto P = HostProvider();
	la::Matrix<double, P> m1(3, 4);
	la::Matrix<double, P> m2(3, 4);
	m1.Fill(2.0);
	m2.Fill(3.0);

	auto v1 = m1.Row(0);
	auto v2 = m2.Row(0);
	const auto sum = v1 + v2;
	const auto diff = v1 - v2;
	const auto prod = v1 % v2;
	const auto scaled = v1 * 2.0;
	EXPECT_DOUBLE_EQ(sum[0], 5.0);
	EXPECT_DOUBLE_EQ(diff[0], -1.0);
	EXPECT_DOUBLE_EQ(prod[0], 6.0);
	EXPECT_DOUBLE_EQ(scaled[0], 4.0);

	v1 %= v2;
	EXPECT_DOUBLE_EQ(v1[0], 6.0);
	EXPECT_NEAR(v1.Dot(v2), 72.0, 1e-10);
	EXPECT_NEAR(v1.EuclideanNorm(), 12.0, 1e-10);
	EXPECT_DOUBLE_EQ(v1.Sum(), 24.0);
	EXPECT_DOUBLE_EQ(v1.Minimum(), 6.0);
	EXPECT_DOUBLE_EQ(v1.Maximum(), 6.0);
	EXPECT_DOUBLE_EQ(v1.AbsoluteMinimum(), 6.0);
	EXPECT_DOUBLE_EQ(v1.AbsoluteMaximum(), 6.0);
	EXPECT_EQ(v1.AbsoluteMinimumIndex(), 0);
	EXPECT_EQ(v1.AbsoluteMaximumIndex(), 0);
}

TEST(DriverTests, MatrixViewNonContiguousBlasAndReductions)
{
	constexpr auto P = HostProvider();
	la::Matrix<double, P> m1(4, 4);
	la::Matrix<double, P> m2(4, 4);
	m1.Fill(2.0);
	m2.Fill(3.0);

	auto s1 = m1.SubMatrix(0, 2, 0, 2);
	auto s2 = m2.SubMatrix(0, 2, 0, 2);
	const auto addRes = s1.Add(s2);
	EXPECT_DOUBLE_EQ(addRes(0, 0), 5.0);
	const auto addTrans = s1.Add(s2, la::MatrixOperation::Transpose, la::MatrixOperation::Transpose);
	EXPECT_DOUBLE_EQ(addTrans(0, 0), 5.0);

	s1.AddEqual(s2);
	EXPECT_DOUBLE_EQ(s1(0, 0), 5.0);
	s1.Scale(2.0);
	EXPECT_DOUBLE_EQ(s1(0, 0), 10.0);
	s1.ElementWiseProduct(s2);
	EXPECT_DOUBLE_EQ(s1(0, 0), 30.0);
	EXPECT_NEAR(s1.EuclideanNorm(), 60.0, 1e-10);

	la::Vector<double, P> x(2);
	x.Fill(1.0);
	const auto d = s1.Dot(x);
	EXPECT_NEAR(d[0], 60.0, 1e-10);
	const auto mul = s1.Multiply(s2);
	EXPECT_NEAR(mul(0, 0), 180.0, 1e-10);

	const auto rSum = s1.RowWiseSum();
	const auto cSum = s1.ColumnWiseSum();
	EXPECT_NEAR(rSum[0], 60.0, 1e-10);
	EXPECT_NEAR(cSum[0], 60.0, 1e-10);
	s1.AddEqualBroadcast(x, true, 1.0);
	s1.ScaleColumns(x);
	EXPECT_NEAR(s1(0, 0), 31.0, 1e-10);

	// Empty matrix ops & AddEqual(Transpose) & Dot into strided VectorView
	la::Matrix<double, P> m0(0, 0);
	la::Vector<double, P> v0(0);
	m0.RandomUniform(1);
	m0.RandomGaussian(1);
	m0.AddEqual(m0);
	m0.Scale(2.0);
	m0.ElementWiseProduct(m0);
	EXPECT_DOUBLE_EQ(m0.EuclideanNorm(), 0.0);
	m0.Dot(v0, v0);

	s1.RandomUniform(1);
	s1.RandomGaussian(1);
	s1.RandomShuffleColumns(1);
	s1.RandomShuffleColumnsPair(s2, 1);
	EXPECT_GT(s1.AbsoluteMaximum(), -1.0);
	la::Vector<int, P> argMinOut(2);
	la::Vector<int, P> argMaxOut(2);
	s1.ColumnWiseArgAbsMinimum(argMinOut);
	s1.ColumnWiseArgAbsMaximum(argMaxOut);

	m0.RandomShuffleColumns(1);
	m0.RandomShuffleColumnsPair(m0, 1);
	m0.MakeIdentity();
	m0.Transpose();

	// Dynamic padded matrix ZeroPadding (MatrixBase.tpp:310, 326)
	la::Matrix<double, P> dynPad(2, 2, la::MatrixPaddedShape { 4, 4 });
	dynPad.Fill(1.0);
	dynPad.ZeroPadding();

	// AddEqual with alpha != 1 on non-contiguous MatrixView (MatrixBase.tpp:510)
	s1.AddEqual(s2, la::MatrixOperation::None, la::MatrixOperation::None, 2.0, 3.0);

	// Non-inner-contiguous (RowStride > 1) and RowMajor paths (MatrixBase.tpp:698-708, 734-739, 809-813, 898-903, 1137-1169)
	la::RowWiseMatrix<double, P> rm1(2, 2);
	rm1.Fill(2.0);
	rm1.AddEqualBroadcast(x, true, 1.0);
	rm1.AddEqualBroadcast(x, false, 1.0);
	rm1.ScaleColumns(x);
	rm1.ColumnWiseArgAbsMinimum(argMinOut);
	rm1.ColumnWiseArgAbsMaximum(argMaxOut);

	la::DenseMatrixView<double, P, la::MatrixLayout::ColumnMajor, la::Dynamic, la::Dynamic, la::Dynamic, la::Dynamic> nonInnerA(
		m1.Data(), 2, 2, 2, m1.LeadingDimension());
	la::DenseMatrixView<double, P, la::MatrixLayout::ColumnMajor, la::Dynamic, la::Dynamic, la::Dynamic, la::Dynamic> nonInnerB(
		m2.Data(), 2, 2, 2, m2.LeadingDimension());
	la::Matrix<double, P>::KroneckerProduct(nonInnerA, x, x);
	nonInnerA.ScaleColumns(x);
	nonInnerA.ColumnWiseArgAbsMinimum(argMinOut);
	nonInnerA.ColumnWiseArgAbsMaximum(argMaxOut);

	la::Matrix<double, P> m3(4, 4);
	m3.Fill(0.0);
	la::DenseMatrixView<double, P, la::MatrixLayout::ColumnMajor, la::Dynamic, la::Dynamic, la::Dynamic, la::Dynamic> nonInnerOut(
		m3.Data(), 2, 2, 2, m3.LeadingDimension());
	nonInnerA.SubMultiply(nonInnerOut, nonInnerB, 2, 2, 2);

	auto sSubOut = m3.SubMatrix(0, 2, 0, 2);
	s1.SubMultiply(sSubOut, s2, 2, 2, 2);

	s1.AddEqual(s2, la::MatrixOperation::Transpose, la::MatrixOperation::Transpose);
	s1.AddEqual(s2, la::MatrixOperation::Transpose, la::MatrixOperation::NoOp);
	s1.AddEqualBroadcast(x, false, 1.0);
	la::Matrix<double, P>::KroneckerProduct(s1, x, x);
	auto stridedOut = m1.Row(0).SubVector(0, 2);
	s1.Dot(stridedOut, x);

	// Empty Vector ops
	v0.CopyFrom(v0.View());
	v0.RandomShufflePair(v0, 1);
	v0.AddEqual(v0);
	v0.Scale(2.0);
	v0.ElementWiseProduct(v0);
	EXPECT_DOUBLE_EQ(v0.Dot(v0), 0.0);
	EXPECT_DOUBLE_EQ(v0.EuclideanNorm(), 0.0);
	EXPECT_DOUBLE_EQ(v0.Sum(), 0.0);

	// Empty Matrix broadcast/reduction/multiply ops
	m0.AddEqualBroadcast(v0, true, 1.0);
	m0.ScaleColumns(v0);
	m0.RowWiseSum(v0);
	m0.ColumnWiseSum(v0);
	m0.Multiply(m0, m0);
}

TEST(DriverTests, TensorViewNonContiguousArithmeticAndReductions)
{
	constexpr auto P = HostProvider();
	la::Tensor<double, P> t1(4, 4, 4);
	la::Tensor<double, P> t2(4, 4, 4);
	t1.Fill(2.0);
	t2.Fill(3.0);

	auto s1 = t1.SubTensor(0, 2, 0, 2, 0, 2);
	auto s2 = t2.SubTensor(0, 2, 0, 2, 0, 2);
	s1.AddEqual(s2);
	EXPECT_DOUBLE_EQ(s1(0, 0, 0), 5.0);
	s1.Scale(2.0);
	EXPECT_DOUBLE_EQ(s1(0, 0, 0), 10.0);
	s1.ElementWiseProduct(s2);
	EXPECT_DOUBLE_EQ(s1(0, 0, 0), 30.0);
	EXPECT_DOUBLE_EQ(s1.Sum(), 240.0);
	EXPECT_DOUBLE_EQ(s1.Minimum(), 30.0);
	EXPECT_DOUBLE_EQ(s1.Maximum(), 30.0);
	EXPECT_DOUBLE_EQ(s1.AbsoluteMinimum(), 30.0);
	EXPECT_DOUBLE_EQ(s1.AbsoluteMaximum(), 30.0);

	// Contiguous Tensor AddEqual, Scale, ElementWiseProduct, BatchedOps & Empty ops
	la::Tensor<double, P> tc1(2, 2, 2);
	la::Tensor<double, P> tc2(2, 2, 2);
	tc1.Fill(2.0);
	tc2.Fill(3.0);
	tc1.AddEqual(tc2);
	tc1.Scale(2.0);
	tc1.ElementWiseProduct(tc2);
	EXPECT_DOUBLE_EQ(tc1(0, 0, 0), 30.0);

	la::Tensor<double, P> t0(0, 0, 0);
	t0.AddEqual(t0);
	t0.Scale(2.0);
	t0.ElementWiseProduct(t0);
	la::Matrix<double, P> m0(0, 0);
	la::Tensor<double, P>::BatchedKroneckerProduct(t0, m0, m0);
	t0.SliceWiseSum(m0);
	t0.BatchedMultiply(t0, t0);

	la::Tensor<double, P> tkOut(2, 2, 2);
	la::Matrix<double, P> mkA(2, 2);
	la::Matrix<double, P> mkB(2, 2);
	mkA.Fill(1.0);
	mkB.Fill(2.0);
	la::Tensor<double, P>::BatchedKroneckerProduct(tkOut, mkA, mkB);
	la::Matrix<double, P> sumOut(2, 2);
	tc1.SliceWiseSum(sumOut);
	EXPECT_DOUBLE_EQ(sumOut(0, 0), 60.0);

	la::Tensor<double, P> t3(4, 4, 4);
	t3.Fill(0.0);
	auto sOut = t3.SubTensor(0, 2, 0, 2, 0, 2);
	s1.BatchedMultiply(sOut, s2);
	EXPECT_DOUBLE_EQ(sOut(0, 0, 0), 180.0);

	// Free-function la::BatchedDot and la::BatchedMultiply
	la::Tensor<double, P> freeBmOut(2, 2, 2, 0.0);
	la::BatchedMultiply(freeBmOut, s1, s2);
	EXPECT_DOUBLE_EQ(freeBmOut(0, 0, 0), 180.0);
	la::Matrix<double, P> freeBdX(2, 2, 1.0);
	la::Matrix<double, P> freeBdY(2, 2, 0.0);
	la::BatchedDot(freeBdY, s1, freeBdX);
	EXPECT_DOUBLE_EQ(freeBdY(0, 0), 60.0);

	// Contiguous BatchedMultiply (M * N * K > 1e6 to exercise cblas_*gemm_batch on OpenBLAS 0.3.32)
	{
		constexpr std::size_t kDim = 500001;
		la::Tensor<float, P> bfLhs(1, kDim, 2, 1.0f);
		la::Tensor<float, P> bfRhs(kDim, 2, 2, 2.0f);
		la::Tensor<float, P> bfOut(1, 2, 2, 0.0f);
		bfLhs.BatchedMultiply(bfOut, bfRhs);
		EXPECT_FLOAT_EQ(bfOut(0, 0, 0), static_cast<float>(2 * kDim));
		la::Tensor<float, P> bfOutT(2, 1, 2, 0.0f);
		bfRhs.BatchedMultiply(bfOutT, bfLhs, la::MatrixOperation::Transpose, la::MatrixOperation::Transpose);
		EXPECT_FLOAT_EQ(bfOutT(0, 0, 0), static_cast<float>(2 * kDim));

		la::Tensor<double, P> bdLhs(1, kDim, 2, 1.0);
		la::Tensor<double, P> bdRhs(kDim, 2, 2, 2.0);
		la::Tensor<double, P> bdOut(1, 2, 2, 0.0);
		bdLhs.BatchedMultiply(bdOut, bdRhs);
		EXPECT_DOUBLE_EQ(bdOut(0, 0, 0), static_cast<double>(2 * kDim));
		la::Tensor<double, P> bdOutT(2, 1, 2, 0.0);
		bdRhs.BatchedMultiply(bdOutT, bdLhs, la::MatrixOperation::Transpose, la::MatrixOperation::Transpose);
		EXPECT_DOUBLE_EQ(bdOutT(0, 0, 0), static_cast<double>(2 * kDim));
	}

	// Remaining TensorBase.tpp paths: BatchedKroneckerProduct (non-contig), SliceWiseSum (non-contig),
	// BatchedDot (empty + non-contig), RandomUniform/Gaussian (empty + non-contig), Sum (empty)
	auto mkASub = m0;
	la::Matrix<double, P> mFull(4, 4);
	mFull.Fill(2.0);
	auto mSubA = mFull.SubMatrix(0, 2, 0, 2);
	auto mSubB = mFull.SubMatrix(2, 2, 2, 2);
	la::Tensor<double, P>::BatchedKroneckerProduct(tkOut, mSubA, mSubB);

	la::Matrix<double, P> sliceSumOut(2, 2);
	s1.SliceWiseSum(sliceSumOut);

	t0.BatchedDot(m0, m0);
	t0.BatchedMultiply(t0, m0);
	la::Matrix<double, P> dotOut(2, 2);
	la::Matrix<double, P> dotIn(2, 2);
	dotIn.Fill(1.0);
	s1.BatchedDot(dotOut, dotIn);
	tc1.BatchedDot(dotOut, dotIn);

	t0.RandomUniform(1);
	t0.RandomGaussian(1);
	EXPECT_DOUBLE_EQ(t0.Sum(), 0.0);
	s1.RandomUniform(1);
	s1.RandomGaussian(1);
}

TEST(DriverTests, BufferMoveAndEdgeCoverage)
{
	constexpr auto P = HostProvider();

	// Empty IsContiguous & PaddingSize & non-contiguous operator[]
	la::Matrix<double, P> m0(0, 0);
	EXPECT_TRUE(m0.IsContiguous());
	la::Tensor<double, P> t0(0, 0, 0);
	EXPECT_TRUE(t0.IsContiguous());
	la::Vector<double, P, 3, 4> vp;
	EXPECT_EQ(vp.PaddingSize(), 1u);

	la::Matrix<double, P> cm(4, 4);
	cm.Fill(1.0);
	auto cmSub = cm.SubMatrix(0, 2, 0, 2);
	cmSub[0] = 9.0;
	const auto& cmSubConst = cmSub;
	EXPECT_DOUBLE_EQ(cmSubConst[0], 9.0);

	// TridiagonalMatrix move ctor
	using tdm = la::TridiagonalMatrix<double, P>;
	std::vector<typename tdm::Row> rows;
	rows.emplace_back(0.0, 2.0, 1.0);
	rows.emplace_back(1.0, 2.0, 0.0);
	tdm tr1(rows);
	tdm trMoved(std::move(tr1));
	EXPECT_EQ(trMoved.Rows(), 2u);

	// Non-owning VectorView and MatrixView assignment
	la::Vector<double, P> vOwner(2);
	vOwner.Fill(1.0);
	la::Vector<double, P> vSrc(2);
	vSrc.Fill(5.0);
	la::VectorView<double, P> vNonOwning(vOwner);
	vNonOwning = vSrc;
	EXPECT_DOUBLE_EQ(vOwner[0], 5.0);

	la::Matrix<double, P> mOwner(2, 2);
	mOwner.Fill(1.0);
	la::Matrix<double, P> mSrc(2, 2);
	mSrc.Fill(7.0);
	la::MatrixView<double, P> mNonOwning(mOwner);
	mNonOwning = mSrc;
	EXPECT_DOUBLE_EQ(mOwner(0, 0), 7.0);
}

TEST(DriverTests, EnumStreamOperators)
{
	std::ostringstream oss;
	oss << la::LinearSystemSolverType::Null << la::LinearSystemSolverType::Lu << la::LinearSystemSolverType::Qr << '\n';
	oss << la::MathDomain::Null << la::MathDomain::Int << la::MathDomain::Float << la::MathDomain::Double << la::MathDomain::UnsignedChar << '\n';
	oss << la::MatrixOperation::None << la::MatrixOperation::Transpose << '\n';
	oss << la::Provider::Null << la::Provider::Mkl << la::Provider::OpenBlas << la::Provider::Aocl << la::Provider::BlasLapack << la::Provider::cuBlas << '\n';
	EXPECT_FALSE(oss.str().empty());
}

TEST(DriverTests, MatrixAndTensorViewEdgeCases)
{
	constexpr auto P = HostProvider();
	la::Matrix<double, P> m1(4, 4);
	la::Matrix<double, P> m2(4, 4);
	m1.Fill(2.0);
	m2.Fill(3.0);
	const auto constRow = std::as_const(m1).Row(0);
	EXPECT_DOUBLE_EQ(constRow[0], 2.0);

	la::Matrix<double, P> m0(0, 0);
	la::Vector<double, P> v0(0);
	m0.CopyFrom(m0);
	la::Matrix<double, P>::KroneckerProduct(m0, v0, v0);

	la::RowWiseMatrix<double, P> rm1(2, 2);
	rm1.Fill(2.0);
	la::RowWiseMatrix<double, P> rmOut(2, 2, 0.0);
	la::Vector<double, P> rSumVec(2, 1.0);
	rm1.RowWiseSum(rSumVec);
	EXPECT_DOUBLE_EQ(rSumVec[0], 4.0);
	rm1.Dot(rSumVec, rSumVec);
	rm1.SubMultiply(rmOut, rm1, 2, 2, 2);
	EXPECT_DOUBLE_EQ(rmOut(0, 0), 8.0);
	la::Matrix<double, P> cmFlip(2, 2, 1.0);
	rm1.SubMultiply(rmOut, cmFlip, 2, 2, 2);
	EXPECT_DOUBLE_EQ(rmOut(0, 0), 4.0);
	rm1.RandomShuffleColumns(1);
	rm1.RandomShuffleColumnsPair(rm1, 1);

	la::Matrix<double, P> m3(4, 4);
	m3.Fill(0.0);
	la::DenseMatrixView<double, P, la::MatrixLayout::ColumnMajor, la::Dynamic, la::Dynamic, la::Dynamic, la::Dynamic> nonInnerA(
		m1.Data(), 2, 2, 2, m1.LeadingDimension());
	la::DenseMatrixView<double, P, la::MatrixLayout::ColumnMajor, la::Dynamic, la::Dynamic, la::Dynamic, la::Dynamic> nonInnerB(
		m2.Data(), 2, 2, 2, m2.LeadingDimension());
	la::DenseMatrixView<double, P, la::MatrixLayout::ColumnMajor, la::Dynamic, la::Dynamic, la::Dynamic, la::Dynamic> nonInnerOut(
		m3.Data(), 2, 2, 2, m3.LeadingDimension());
	nonInnerA.Multiply(nonInnerOut, nonInnerB);
	EXPECT_DOUBLE_EQ(nonInnerOut(0, 0), 12.0);

	la::Tensor<double, P> tSrc(2, 2, 2, 4.0);
	la::Tensor<double, P> tDst(2, 2, 2, 1.0);
	tDst = std::move(tSrc);
	EXPECT_DOUBLE_EQ(tDst(0, 0, 0), 4.0);
	const auto tDstHost = tDst.Get();
	tDst.CopyFrom(tDstHost);

	la::Matrix<double, P> mkA(2, 2, 1.0);
	la::Tensor<double, P>::BatchedKroneckerProduct(tDst, mkA, rm1);

	la::Tensor<double, P> t4(4, 4, 4, 2.0);
	la::Tensor<double, P> t5(4, 4, 4, 0.0);
	auto subT4 = t4.SubTensor(0, 2, 0, 2, 0, 2);
	auto subT5 = t5.SubTensor(0, 2, 0, 2, 0, 2);
	subT4.BatchedMultiply(subT5, mkA);
	EXPECT_DOUBLE_EQ(subT5(0, 0, 0), 4.0);

	la::Vector<double, P> vContig(2);
	vContig.CopyFrom(rSumVec.View());
	auto stridedV0 = m1.Row(0).SubVector(0, 2);
	auto stridedV1 = m1.Row(1).SubVector(0, 2);
	stridedV0.RandomShufflePair(stridedV1, 1);
}

TEST(DriverTests, SparseVectorViews)
{
	constexpr auto P = HostProvider();
	using Sv = la::SparseVector<double, P>;

	static_assert(la::IsSparseVector<Sv>);
	static_assert(la::IsSparseVector<la::SparseVectorView<double, P>>);
	static_assert(la::IsSparseVector<la::SparseVectorView<const double, P>>);

	// SparseVector: unsorted + duplicate merging, views, copy/move assignment, norms
	const std::vector<Sv::SparseKeyValuePair> svPairs { { 3, 2.0 }, { 1, 1.5 }, { 3, 2.5 } };
	Sv sv1(svPairs, 5);
	EXPECT_EQ(sv1.Size(), 5u);
	EXPECT_EQ(sv1.NonZeroes(), 2u);
	const auto sv1Dense = sv1.Get();
	EXPECT_DOUBLE_EQ(sv1Dense[1], 1.5);
	EXPECT_DOUBLE_EQ(sv1Dense[3], 4.5);

	la::SparseVectorView<double, P> svMutView = sv1;
	la::SparseVectorView<const double, P> svConstView = svMutView;
	EXPECT_EQ(svConstView.Size(), 5u);
	EXPECT_DOUBLE_EQ(svConstView.AbsoluteMaximum(), 4.5);
	EXPECT_NEAR(svConstView.EuclideanNorm(), std::hypot(1.5, 4.5), 1e-12);
	svMutView.Scale(2.0);
	EXPECT_DOUBLE_EQ(sv1.Get()[3], 9.0);

	Sv sv2(svConstView);
	sv2.AddEqual(svConstView, 0.5);
	EXPECT_DOUBLE_EQ(sv2.Get()[3], 13.5);
	Sv sv3;
	sv3 = sv2;
	EXPECT_DOUBLE_EQ(sv3.Get()[1], 4.5);
	sv3 = sv1;
	EXPECT_DOUBLE_EQ(sv3.Get()[1], 3.0);
	Sv svMoved(std::move(sv3));
	EXPECT_EQ(svMoved.Size(), 5u);
	EXPECT_EQ(sv3.Size(), 0u);
	Sv svMoveAssign;
	svMoveAssign = std::move(svMoved);
	EXPECT_DOUBLE_EQ(svMoveAssign.Get()[3], 9.0);

	Sv svEmpty;
	EXPECT_TRUE(svEmpty.Empty());
	EXPECT_DOUBLE_EQ(svEmpty.EuclideanNorm(), 0.0);
	EXPECT_DOUBLE_EQ(svEmpty.AbsoluteMaximum(), 0.0);
	EXPECT_TRUE(svEmpty.Get().empty());
}

TEST(DriverTests, SparseMatrixViews)
{
	constexpr auto P = HostProvider();
	using SmCsr = la::SparseMatrix<double, P, la::SparseFormat::CSR>;
	using SmCsc = la::SparseMatrix<double, P, la::SparseFormat::CSC>;

	static_assert(la::IsSparseMatrix<SmCsr>);
	static_assert(la::IsCsrMatrix<SmCsr>);
	static_assert(la::IsCscMatrix<SmCsc>);
	static_assert(la::IsCsrMatrix<la::SparseMatrixView<const double, P, la::SparseFormat::CSR>>);
	static_assert(la::IsCscMatrix<la::SparseMatrixView<const double, P, la::SparseFormat::CSC>>);

	std::ostringstream fmtOss;
	fmtOss << la::SparseFormat::CSR << la::SparseFormat::CSC;
	EXPECT_EQ(fmtOss.str(), "CSRCSC");

	// SparseMatrix CSR: unsorted + duplicate merging, Row() view, Transposed() CSC view, Values(), copy/move
	const std::vector<SmCsr::SparseKeyValueTriple> triples {
		{ 2, 1, 5.0 },
		{ 0, 2, 3.0 },
		{ 0, 0, 1.0 },
		{ 0, 2, 2.0 },
	};
	SmCsr csr(triples, 3, 4);
	EXPECT_EQ(csr.Rows(), 3u);
	EXPECT_EQ(csr.Cols(), 4u);
	EXPECT_EQ(csr.NonZeroes(), 3u);
	EXPECT_EQ(csr.OuterSize(), 3u);
	EXPECT_EQ(csr.InnerSize(), 4u);
	const auto csrDense = csr.AsDense();
	EXPECT_DOUBLE_EQ(csrDense(0, 0), 1.0);
	EXPECT_DOUBLE_EQ(csrDense(0, 2), 5.0);
	EXPECT_DOUBLE_EQ(csrDense(2, 1), 5.0);
	EXPECT_DOUBLE_EQ(csrDense(1, 0), 0.0);

	// Zero-copy Row(i) view on CSR
	auto row0 = csr.Row(0);
	EXPECT_EQ(row0.Size(), 4u);
	EXPECT_EQ(row0.NonZeroes(), 2u);
	EXPECT_DOUBLE_EQ(row0.Get()[2], 5.0);
	row0.Scale(2.0);
	EXPECT_DOUBLE_EQ(csr.AsDense()(0, 2), 10.0);
	const auto constRow1 = std::as_const(csr).Row(1);
	EXPECT_EQ(constRow1.NonZeroes(), 0u);

	// Zero-copy SparseMatrixView (no thirdPartyHandle) & Transposed() view (CSR -> CSC)
	la::SparseMatrixView<double, P, la::SparseFormat::CSR> csrView = csr;
	EXPECT_EQ(csrView.ThirdPartyHandle(), 0u);
	la::SparseMatrixView<const double, P, la::SparseFormat::CSR> csrConstView = csrView;
	auto cscTransView = csrConstView.Transposed();
	static_assert(la::IsCscMatrix<decltype(cscTransView)>);
	EXPECT_EQ(cscTransView.Rows(), 4u);
	EXPECT_EQ(cscTransView.Cols(), 3u);
	EXPECT_DOUBLE_EQ(cscTransView.AsDense()(2, 0), 10.0);
	EXPECT_DOUBLE_EQ(cscTransView.AsDense()(1, 2), 5.0);

	// Zero-copy Column(j) view on CSC
	auto col0 = csrView.Transposed().Column(0);
	EXPECT_EQ(col0.Size(), 4u);
	EXPECT_EQ(col0.NonZeroes(), 2u);
	EXPECT_DOUBLE_EQ(col0.Get()[2], 10.0);

	// Owning CSC matrix & copy/move/Add/Scale/SparseEye
	SmCsc csc(triples, 3, 4);
	EXPECT_EQ(csc.NonZeroes(), 3u);
	EXPECT_DOUBLE_EQ(csc.AsDense()(0, 2), 5.0);
	EXPECT_EQ(std::as_const(csc).Column(2).NonZeroes(), 1u);

	const auto eye = la::SparseEye<double, P>(3);
	EXPECT_EQ(eye.NonZeroes(), 3u);
	EXPECT_DOUBLE_EQ(eye.AsDense()(1, 1), 1.0);

	SmCsr csrCopy(csr);
	csrCopy.AddEqual(csrConstView, 1.0);
	EXPECT_DOUBLE_EQ(csrCopy.AsDense()(0, 2), 20.0);
	const auto csrSum = csr + csrCopy;
	EXPECT_DOUBLE_EQ(csrSum.AsDense()(0, 2), 30.0);
	SmCsr csrAssign;
	csrAssign = csrSum;
	csrAssign = csr;
	EXPECT_DOUBLE_EQ(csrAssign.AsDense()(0, 2), 10.0);
	SmCsr csrMoveAssign;
	csrMoveAssign = std::move(csrAssign);
	EXPECT_DOUBLE_EQ(csrMoveAssign.AsDense()(0, 2), 10.0);

	std::ostringstream matOss;
	matOss << csrConstView;
	EXPECT_FALSE(matOss.str().empty());
}

TEST(DriverTests, SparseCgSolver)
{
	constexpr auto P = HostProvider();
	using SmCsr = la::SparseMatrix<double, P, la::SparseFormat::CSR>;
	constexpr std::size_t n = 6;

	// Build SPD 6x6 tridiagonal CSR matrix (4 on diag, -1 on off-diagonals)
	std::vector<SmCsr::SparseKeyValueTriple> spdTriples;
	for (std::size_t i = 0; i < n; ++i)
	{
		spdTriples.emplace_back(i, i, 4.0);
		if (i > 0)
			spdTriples.emplace_back(i, i - 1, -1.0);
		if (i + 1 < n)
			spdTriples.emplace_back(i, i + 1, -1.0);
	}
	SmCsr spd(spdTriples, n, n);

	la::Vector<double, P> xTrue(n);
	for (std::size_t i = 0; i < n; ++i)
		xTrue[i] = static_cast<double>(i + 1);
	la::Vector<double, P> bSpd(n, 0.0);
	spd.Dot(bSpd, xTrue);

	la::sparse::CgSolver<double, P> cgInvalid;
	EXPECT_FALSE(cgInvalid.IsValid());
	la::Vector<double, P> xTmp(n, 0.0);
	la::Matrix<double, P> XTmp(n, 2, 0.0);
	EXPECT_FALSE(cgInvalid.Solve(xTmp, bSpd));
	EXPECT_FALSE(cgInvalid.Solve(xTmp));
	EXPECT_FALSE(cgInvalid.Solve(XTmp, XTmp));
	EXPECT_FALSE(cgInvalid.Solve(XTmp));

	la::sparse::CgSolver<double, P> cg(spd, 200, 1e-12);
	EXPECT_TRUE(cg.IsValid());
	xTmp.Fill(0.0);
	EXPECT_TRUE(cg.Solve(xTmp, bSpd));
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(xTmp[i], xTrue[i], 1e-9);

	EXPECT_TRUE(cg.Solve(xTmp, bSpd));

	la::Vector<double, P> bZero(n, 0.0);
	xTmp.Fill(1.0);
	EXPECT_TRUE(cg.Solve(xTmp, bZero));
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(xTmp[i], 0.0, 1e-12);

	xTmp.CopyFrom(bSpd);
	EXPECT_TRUE(cg.Solve(xTmp));
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(xTmp[i], xTrue[i], 1e-9);

	la::ColumnWiseMatrix<double, P> BCol(n, 2, 0.0);
	la::ColumnWiseMatrix<double, P> XCol(n, 2, 0.0);
	for (std::size_t i = 0; i < n; ++i)
	{
		BCol(i, 0) = bSpd[i];
		BCol(i, 1) = 2.0 * bSpd[i];
	}
	EXPECT_TRUE(cg.Solve(XCol, BCol));
	for (std::size_t i = 0; i < n; ++i)
	{
		EXPECT_NEAR(XCol(i, 0), xTrue[i], 1e-9);
		EXPECT_NEAR(XCol(i, 1), 2.0 * xTrue[i], 1e-9);
	}
	XCol.CopyFrom(BCol);
	EXPECT_TRUE(cg.Solve(XCol));
	EXPECT_NEAR(XCol(0, 1), 2.0 * xTrue[0], 1e-9);

	la::RowWiseMatrix<double, P> BRow(n, 2, 0.0);
	la::RowWiseMatrix<double, P> XRow(n, 2, 0.0);
	for (std::size_t i = 0; i < n; ++i)
	{
		BRow(i, 0) = bSpd[i];
		BRow(i, 1) = 3.0 * bSpd[i];
	}
	EXPECT_TRUE(cg.Solve(XRow, BRow));
	EXPECT_NEAR(XRow(0, 1), 3.0 * xTrue[0], 1e-9);
	XRow.CopyFrom(BRow);
	EXPECT_TRUE(cg.Solve(XRow));
	EXPECT_NEAR(XRow(0, 1), 3.0 * xTrue[0], 1e-9);

	la::sparse::CgSolver<double, P> cgShort(1, 1e-15);
	EXPECT_TRUE(cgShort.Factor(spd));
	xTmp.Fill(0.0);
	EXPECT_FALSE(cgShort.Solve(xTmp, bSpd));
}

TEST(DriverTests, SparseBiCgStabSolver)
{
	constexpr auto P = HostProvider();
	using SmCsr = la::SparseMatrix<double, P, la::SparseFormat::CSR>;
	constexpr std::size_t n = 6;

	// Build non-symmetric 6x6 CSR matrix (4 on diag, -1.5 sub-diag, -0.5 super-diag)
	std::vector<SmCsr::SparseKeyValueTriple> nsTriples;
	for (std::size_t i = 0; i < n; ++i)
	{
		nsTriples.emplace_back(i, i, 4.0);
		if (i > 0)
			nsTriples.emplace_back(i, i - 1, -1.5);
		if (i + 1 < n)
			nsTriples.emplace_back(i, i + 1, -0.5);
	}
	SmCsr nsMat(nsTriples, n, n);

	la::Vector<double, P> xTrue(n);
	for (std::size_t i = 0; i < n; ++i)
		xTrue[i] = static_cast<double>(i + 1);
	la::Vector<double, P> bNs(n, 0.0);
	nsMat.Dot(bNs, xTrue);

	la::Vector<double, P> xTmp(n, 0.0);
	la::Matrix<double, P> XTmp(n, 2, 0.0);
	la::sparse::BiCgStabSolver<double, P> bicgInvalid;
	EXPECT_FALSE(bicgInvalid.IsValid());
	EXPECT_FALSE(bicgInvalid.Solve(xTmp, bNs));
	EXPECT_FALSE(bicgInvalid.Solve(xTmp));
	EXPECT_FALSE(bicgInvalid.Solve(XTmp, XTmp));
	EXPECT_FALSE(bicgInvalid.Solve(XTmp));

	la::sparse::BiCgStabSolver<double, P> bicg(nsMat, 200, 1e-12);
	EXPECT_TRUE(bicg.IsValid());
	xTmp.Fill(0.0);
	EXPECT_TRUE(bicg.Solve(xTmp, bNs));
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(xTmp[i], xTrue[i], 1e-9);

	EXPECT_TRUE(bicg.Solve(xTmp, bNs));
	la::Vector<double, P> bZero(n, 0.0);
	xTmp.Fill(1.0);
	EXPECT_TRUE(bicg.Solve(xTmp, bZero));
	EXPECT_NEAR(xTmp[0], 0.0, 1e-12);

	xTmp.CopyFrom(bNs);
	EXPECT_TRUE(bicg.Solve(xTmp));
	EXPECT_NEAR(xTmp[0], xTrue[0], 1e-9);

	la::ColumnWiseMatrix<double, P> BCol(n, 2, 0.0);
	la::ColumnWiseMatrix<double, P> XCol(n, 2, 0.0);
	la::RowWiseMatrix<double, P> BRow(n, 2, 0.0);
	la::RowWiseMatrix<double, P> XRow(n, 2, 0.0);
	for (std::size_t i = 0; i < n; ++i)
	{
		BCol(i, 0) = bNs[i];
		BCol(i, 1) = 2.0 * bNs[i];
		BRow(i, 0) = bNs[i];
		BRow(i, 1) = 3.0 * bNs[i];
	}
	EXPECT_TRUE(bicg.Solve(XCol, BCol));
	EXPECT_NEAR(XCol(0, 1), 2.0 * xTrue[0], 1e-9);
	XCol.CopyFrom(BCol);
	EXPECT_TRUE(bicg.Solve(XCol));
	EXPECT_NEAR(XCol(0, 1), 2.0 * xTrue[0], 1e-9);

	EXPECT_TRUE(bicg.Solve(XRow, BRow));
	EXPECT_NEAR(XRow(0, 1), 3.0 * xTrue[0], 1e-9);
	XRow.CopyFrom(BRow);
	EXPECT_TRUE(bicg.Solve(XRow));
	EXPECT_NEAR(XRow(0, 1), 3.0 * xTrue[0], 1e-9);

	la::sparse::BiCgStabSolver<double, P> bicgShort(1, 1e-15);
	EXPECT_TRUE(bicgShort.Factor(nsMat));
	xTmp.Fill(0.0);
	EXPECT_FALSE(bicgShort.Solve(xTmp, bNs));
}

TEST(DriverTests, HostKernelDenseLevel3Multiply)
{
	constexpr auto P = HostProvider();
	la::ColumnWiseMatrix<double, P> A(3, 3, 2.0);
	la::ColumnWiseMatrix<double, P> B(3, 3, 3.0);
	la::ColumnWiseMatrix<double, P> C(3, 3, 1.0);
	la::host::kernel::Multiply<la::MatrixOperation::NoOp, la::MatrixOperation::NoOp>(C, A, B, 2.0, 0.5);
	EXPECT_NEAR(C(0, 0), 36.5, 1e-10);
	la::host::kernel::Multiply<la::MatrixOperation::Transpose, la::MatrixOperation::NoOp>(C, A, B, 1.0, 0.0);
	EXPECT_NEAR(C(0, 0), 18.0, 1e-10);
	la::host::kernel::Multiply<la::MatrixOperation::NoOp, la::MatrixOperation::Transpose>(C, A, B, 1.0, 0.0);
	EXPECT_NEAR(C(0, 0), 18.0, 1e-10);
	la::host::kernel::Multiply<la::MatrixOperation::Transpose, la::MatrixOperation::Transpose>(C, A, B, 1.0, 0.0);
	EXPECT_NEAR(C(0, 0), 18.0, 1e-10);

	la::RowWiseMatrix<double, P> AR(3, 3, 2.0);
	la::RowWiseMatrix<double, P> BR(3, 3, 3.0);
	la::RowWiseMatrix<double, P> CR(3, 3, 1.0);
	la::host::kernel::Multiply<la::MatrixOperation::NoOp, la::MatrixOperation::NoOp>(CR, AR, BR, 2.0, 0.5);
	EXPECT_NEAR(CR(0, 0), 36.5, 1e-10);
}

TEST(DriverTests, HostKernelSparseAxpy)
{
	std::vector<double> z(4, 1.0);
	const std::vector<double> xVals { 2.0, 4.0 };
	const std::vector<int> xIdx { 1, 3 };
	la::host::kernel::SparseAxpy(z.data(), xVals.data(), xIdx.data(), 2, 1.0);
	EXPECT_DOUBLE_EQ(z[1], 3.0);
	la::host::kernel::SparseAxpy(z.data(), xVals.data(), xIdx.data(), 2, -1.0);
	EXPECT_DOUBLE_EQ(z[1], 1.0);
	la::host::kernel::SparseAxpy(z.data(), xVals.data(), xIdx.data(), 2, 2.5);
	EXPECT_DOUBLE_EQ(z[1], 6.0);
}

TEST(DriverTests, HostKernelSparseCsrSpMv)
{
	constexpr std::array<double, 16> vals { 1.0, 2.0, 3.0, 4.0, 5.0 };
	constexpr std::array<int, 16> cols { 0, 1, 1, 0, 2 };
	constexpr std::array<int, 4> rows { 0, 2, 3, 5 };
	constexpr std::array<double, 3> x { 1.0, 2.0, 3.0 };
	std::array<double, 3> y { 1.0, 1.0, 1.0 };
	la::host::kernel::CsrSpMv(y.data(), vals.data(), cols.data(), rows.data(), 3, 3, x.data(), la::MatrixOperation::None, 2.0, 0.5);
	EXPECT_NEAR(y[0], 10.5, 1e-12);
	y.fill(1.0);
	la::host::kernel::CsrSpMv(y.data(), vals.data(), cols.data(), rows.data(), 3, 3, x.data(), la::MatrixOperation::Transpose, 2.0, 0.5);
	EXPECT_NEAR(y[0], 26.5, 1e-12);
	y.fill(0.0);
	la::host::kernel::CsrSpMv(y.data(), vals.data(), cols.data(), rows.data(), 3, 3, x.data(), la::MatrixOperation::Transpose, 1.0, 0.0);
	EXPECT_NEAR(y[0], 13.0, 1e-12);
}

TEST(DriverTests, HostKernelSparseCsrSpMm)
{
	const std::vector<double> vals { 1.0, 2.0, 3.0, 4.0, 5.0 };
	const std::vector<int> cols { 0, 1, 1, 0, 2 };
	const std::vector<int> rows { 0, 2, 3, 5 };
	std::vector<double> matOut(6, 1.0);
	const std::vector<double> matIn { 1.0, 2.0, 3.0, 2.0, 1.0, 0.0 };
	la::host::kernel::CsrSpMm(matOut.data(), 3, vals.data(), cols.data(), rows.data(), 3, 3, matIn.data(), 3, 2, la::MatrixOperation::None, 2.0, 0.5);
	EXPECT_NEAR(matOut[0], 10.5, 1e-12);
	matOut.assign(6, 1.0);
	la::host::kernel::CsrSpMm(matOut.data(), 3, vals.data(), cols.data(), rows.data(), 3, 3, matIn.data(), 3, 2, la::MatrixOperation::Transpose, 2.0, 0.5);
	EXPECT_NEAR(matOut[0], 26.5, 1e-12);
	matOut.assign(6, 0.0);
	la::host::kernel::CsrSpMm(matOut.data(), 3, vals.data(), cols.data(), rows.data(), 3, 3, matIn.data(), 3, 2, la::MatrixOperation::Transpose, 1.0, 0.0);
	EXPECT_NEAR(matOut[0], 13.0, 1e-12);
}

TEST(DriverTests, RoutinesForwardersDenseLevel1)
{
	constexpr auto P = HostProvider();
	std::vector<double> z { 1.0, -5.0, 2.0, 0.5, -1.0, 4.0 };
	const std::vector<double> x { 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
	la::routines::AddEqual<P>(z.data(), x.data(), 3, 2, 2, 2.0);
	EXPECT_DOUBLE_EQ(z[0], 3.0);
	la::routines::Scale<P>(z.data(), 3, 2, 0.5);
	EXPECT_DOUBLE_EQ(z[0], 1.5);
	EXPECT_EQ(la::routines::ArgAbsMin<P>(z.data(), 3, 2), 2);
	EXPECT_EQ(la::routines::ArgAbsMax<P>(z.data(), 3, 2), 1);
	EXPECT_NEAR(la::routines::Dot<P>(z.data(), x.data(), 3, 2, 2), 4.0, 1e-12);
	EXPECT_NEAR(la::routines::AbsoluteSum<P>(z.data(), 3, 2), 4.0, 1e-12);
	EXPECT_GT(la::routines::EuclideanNorm<P>(z.data(), 3, 2), 0.0);
}

TEST(DriverTests, RoutinesForwardersDenseLevel2)
{
	constexpr auto P = HostProvider();
	const std::vector<double> mat { 1.0, 2.0, 3.0, 4.0 };
	const std::vector<double> vec { 1.0, 2.0 };
	std::vector<double> mvOut(2, 0.0);
	la::routines::Dot<P>(mvOut.data(), mat.data(), 2, 2, 2, vec.data(), la::MatrixOperation::None, 1.0, 0.0);
	EXPECT_NEAR(mvOut[0], 7.0, 1e-12);
	la::routines::Dot<P>(mvOut.data(), mat.data(), 2, 2, 2, vec.data(), la::MatrixOperation::Transpose, 1.0, 0.0);
	EXPECT_NEAR(mvOut[0], 5.0, 1e-12);
}

TEST(DriverTests, RoutinesForwardersDenseLevel3)
{
	constexpr auto P = HostProvider();
	const std::vector<double> mat { 1.0, 2.0, 3.0, 4.0 };
	std::vector<double> mmOut(4, 0.0);
	la::routines::SubMultiply<P>(mmOut.data(), 2, mat.data(), 2, mat.data(), 2, 2, 2, 2, la::MatrixOperation::None, la::MatrixOperation::None, 1.0, 0.0);
	EXPECT_NEAR(mmOut[0], 7.0, 1e-12);
}

TEST(DriverTests, RoutinesForwardersDenseLapackLu)
{
	constexpr auto P = HostProvider();
	std::vector<double> luMat { 4.0, 1.0, 2.0, 3.0 };
	std::vector<int> piv(2, 0);
	ASSERT_TRUE(la::routines::LuFactorization<P>(luMat.data(), 2, 2, piv.data()));
	std::vector<double> rhs { 6.0, 4.0 };
	ASSERT_TRUE(la::routines::LuSolve<P>(luMat.data(), 2, 2, rhs.data(), 1, 2, piv.data(), la::MatrixOperation::None));
	EXPECT_NEAR(rhs[0], 1.0, 1e-12);
	EXPECT_NEAR(rhs[1], 1.0, 1e-12);
	rhs = { 5.0, 5.0 };
	ASSERT_TRUE(la::routines::LuSolve<P>(luMat.data(), 2, 2, rhs.data(), 1, 2, piv.data(), la::MatrixOperation::Transpose));
	EXPECT_NEAR(rhs[0], 1.0, 1e-12);
	EXPECT_NEAR(rhs[1], 1.0, 1e-12);
}

TEST(DriverTests, RoutinesForwardersDenseLapackQr)
{
	constexpr auto P = HostProvider();
	std::vector<double> qrMat { 4.0, 1.0, 2.0, 3.0 };
	std::vector<double> tau(2, 0.0);
	std::uintptr_t workPtr = 0;
	std::size_t workSize = 0;
	ASSERT_TRUE(la::routines::QrFactorization<P>(qrMat.data(), 2, 2, tau.data(), workPtr, workSize));
	std::vector<double> rhs { 6.0, 4.0 };
	ASSERT_TRUE(la::routines::QrSolve<P>(qrMat.data(), 2, 2, rhs.data(), 1, 2, tau.data(), workPtr, workSize, la::MatrixOperation::None));
	EXPECT_NEAR(rhs[0], 1.0, 1e-12);
	EXPECT_NEAR(rhs[1], 1.0, 1e-12);
	rhs = { 5.0, 5.0 };
	ASSERT_TRUE(la::routines::QrSolve<P>(qrMat.data(), 2, 2, rhs.data(), 1, 2, tau.data(), workPtr, workSize, la::MatrixOperation::Transpose));
	EXPECT_NEAR(rhs[0], 1.0, 1e-12);
	EXPECT_NEAR(rhs[1], 1.0, 1e-12);
}

TEST(DriverTests, RoutinesForwardersSparseLapack)
{
	constexpr auto P = HostProvider();
	const std::vector<double> lower { 0.0, -1.0, -1.0 };
	const std::vector<double> diag { 4.0, 4.0, 4.0 };
	const std::vector<double> upper { -1.0, -1.0, 0.0 };
	std::vector<double> triRhs { 3.0, 2.0, 3.0 };
	std::vector<double> triOut(3, 0.0);
	std::vector<double> triWork(3, 0.0);
	std::uintptr_t workPtr = 0;
	std::size_t workSize = 0;
	la::routines::ThomasAlgorithm<P>(triOut.data(), 3, lower.data(), diag.data(), upper.data(), triRhs.data(), 3, triWork.data(), 3, 1, la::MatrixOperation::None);
	for (std::size_t i = 0; i < 3; ++i)
		EXPECT_NEAR(triOut[i], 1.0, 1e-12);
	la::routines::BatchedTridiagonalSolver<P>(triRhs.data(), 3, 1, 3, lower.data(), diag.data(), upper.data(), workPtr, workSize, la::MatrixOperation::None);
	for (std::size_t i = 0; i < 3; ++i)
		EXPECT_NEAR(triRhs[i], 1.0, 1e-12);
	EXPECT_FALSE((la::routines::SparseQrSolve<P, double>(nullptr, nullptr, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0)));
}

TEST(DriverTests, ContiguousTensorViewOperations)
{
	constexpr auto P = HostProvider();
	using ViewD = la::TensorView<double, P, la::TensorLayout::RowColSlice>;

	std::vector<double> bufA(2 * 3 * 2, 0.0);
	std::vector<double> bufB(2 * 3 * 2, 0.0);
	ViewD viewA(bufA.data(), 2, 3, 2, 1, 2, 6);
	ViewD viewB(bufB.data(), 2, 3, 2, 1, 2, 6);

	viewA.Fill(3.0);
	EXPECT_NEAR(viewA.Sum(), 36.0, 1e-12);
	viewB.CopyFrom(viewA);
	EXPECT_NEAR(viewB.Sum(), 36.0, 1e-12);

	viewA.LinSpace(-2.0, 9.0);
	EXPECT_NEAR(viewA.Minimum(), -2.0, 1e-12);
	EXPECT_NEAR(viewA.Maximum(), 9.0, 1e-12);
	EXPECT_NEAR(viewA.AbsoluteMinimum(), 0.0, 1e-12);
	EXPECT_NEAR(viewA.AbsoluteMaximum(), 9.0, 1e-12);

	viewA.AddEqual(viewB, 2.0);
	EXPECT_NEAR(viewA(0, 0, 0), 4.0, 1e-12);

	viewA.Scale(0.5);
	EXPECT_NEAR(viewA(0, 0, 0), 2.0, 1e-12);

	viewA.ElementWiseProduct(viewB, 2.0);
	EXPECT_NEAR(viewA(0, 0, 0), 12.0, 1e-12);

	viewA.RandomUniform(42u);
	EXPECT_GE(viewA.Minimum(), 0.0);

	std::vector<double> outBuf(2 * 3, 0.0);
	la::DenseMatrixView<double, P, la::MatrixLayout::ColumnMajor> outView(outBuf.data(), 2, 3, 1, 2);
	viewB.SliceWiseSum(outView);
	EXPECT_NEAR(outView(0, 0), 6.0, 1e-12);

	// Contiguous BatchedMultiply (double and float)
	std::vector<double> lhsBuf(2 * 2 * 2, 1.0);
	std::vector<double> rhsBuf(2 * 2 * 2, 2.0);
	std::vector<double> mulBuf(2 * 2 * 2, 0.0);
	ViewD lhsV(lhsBuf.data(), 2, 2, 2, 1, 2, 4);
	ViewD rhsV(rhsBuf.data(), 2, 2, 2, 1, 2, 4);
	ViewD mulV(mulBuf.data(), 2, 2, 2, 1, 2, 4);
	lhsV.BatchedMultiply(mulV, rhsV);
	EXPECT_NEAR(mulV(0, 0, 0), 4.0, 1e-12);

	std::vector<float> lhsF(2 * 2 * 2, 1.0f);
	std::vector<float> rhsF(2 * 2 * 2, 3.0f);
	std::vector<float> mulF(2 * 2 * 2, 0.0f);
	la::TensorView<float, P, la::TensorLayout::RowColSlice> lhsVF(lhsF.data(), 2, 2, 2, 1, 2, 4);
	la::TensorView<float, P, la::TensorLayout::RowColSlice> rhsVF(rhsF.data(), 2, 2, 2, 1, 2, 4);
	la::TensorView<float, P, la::TensorLayout::RowColSlice> mulVF(mulF.data(), 2, 2, 2, 1, 2, 4);
	lhsVF.BatchedMultiply(mulVF, rhsVF);
	EXPECT_NEAR(mulVF(0, 0, 0), 6.0f, 1e-5f);

	// Non-contiguous 1x1x1 LinSpace branch (n == 1)
	la::Tensor<double, P> paddedOne(1, 1, 1, 0.0);
	la::TensorView<double, P, la::TensorLayout::RowColSlice> nonContigOne(paddedOne.Data(), 1, 1, 1, 2, 2, 2);
	nonContigOne.LinSpace(7.0, 9.0);
	EXPECT_NEAR(nonContigOne(0, 0, 0), 7.0, 1e-12);
	EXPECT_NEAR(paddedOne.Sum(), 7.0, 1e-12);
}

TEST(DriverTests, ContiguousMatrixViewOperations)
{
	constexpr auto P = HostProvider();
	using MatViewD = la::DenseMatrixView<double, P, la::MatrixLayout::ColumnMajor>;

	std::vector<double> bufA { -3.0, 1.0, 4.0, -2.0 };
	std::vector<double> bufB { 2.0, 2.0, 2.0, 2.0 };
	MatViewD viewA(bufA.data(), 2, 2, 1, 2);
	MatViewD viewB(bufB.data(), 2, 2, 1, 2);

	EXPECT_NEAR(viewA.Minimum(), -3.0, 1e-12);
	EXPECT_NEAR(viewA.Maximum(), 4.0, 1e-12);
	EXPECT_NEAR(viewA.AbsoluteMinimum(), 1.0, 1e-12);
	EXPECT_NEAR(viewA.Sum(), 0.0, 1e-12);
	EXPECT_NEAR(viewA.EuclideanNorm(), std::sqrt(30.0), 1e-12);

	viewA.AddEqual(viewB, la::MatrixOperation::None, la::MatrixOperation::None, 1.0, 2.0);
	EXPECT_NEAR(viewA(0, 0), 1.0, 1e-12);

	viewA.Scale(3.0);
	EXPECT_NEAR(viewA(0, 0), 3.0, 1e-12);

	viewA.ElementWiseProduct(viewB, 0.5);
	EXPECT_NEAR(viewA(0, 0), 3.0, 1e-12);

	la::Matrix<double, P> emptyMat;
	EXPECT_DOUBLE_EQ(emptyMat.Sum(), 0.0);
}

TEST(DriverTests, SparseTensorMoveAndEmptyCopy)
{
	constexpr auto P = HostProvider();
	using St = la::SparseTensor<double, P>;

	St emptySt;
	St copyOfEmpty(emptySt);
	EXPECT_TRUE(copyOfEmpty.Empty());

	std::vector<std::vector<St::SparseKeyValueTriple>> slices(2);
	slices[0].emplace_back(0, 0, 2.0);
	slices[1].emplace_back(1, 1, 3.0);
	St a(slices, 2, 2);
	St b(slices, 2, 2);
	b = std::move(a);
	EXPECT_EQ(b.Matrices(), 2u);
	EXPECT_TRUE(a.Empty());

	St* selfPtr = &b;
	b = std::move(*selfPtr);
	EXPECT_EQ(b.Matrices(), 2u);
}

TEST(DriverTests, SparseVectorEmptyAndSelfAssign)
{
	constexpr auto P = HostProvider();
	using Sv = la::SparseVector<double, P>;

	Sv emptyFromPairs(std::vector<Sv::SparseKeyValuePair> {}, 5);
	EXPECT_EQ(emptyFromPairs.NonZeroes(), 0u);
	Sv copyOfEmpty(emptyFromPairs);
	EXPECT_EQ(copyOfEmpty.NonZeroes(), 0u);

	Sv sv({ { 1, 4.0 }, { 3, -2.0 } }, 5);
	Sv* selfPtr = &sv;
	sv = *selfPtr;
	sv = std::move(*selfPtr);
	EXPECT_EQ(sv.NonZeroes(), 2u);
}

TEST(DriverTests, SparseMatrixEmptyAndOverloads)
{
	constexpr auto P = HostProvider();
	using Sm = la::SparseMatrix<double, P, la::SparseFormat::CSR>;

	Sm zeroRows(std::vector<Sm::SparseKeyValueTriple> {}, 0, 3);
	EXPECT_EQ(zeroRows.Rows(), 0u);

	Sm a({ { 0, 0, 2.0 }, { 1, 1, 3.0 } }, 2, 2);
	Sm* selfPtr = &a;
	a = *selfPtr;
	a = std::move(*selfPtr);
	EXPECT_EQ(a.NonZeroes(), 2u);

	la::Matrix<double, P> rhs(2, 2, 1.0);
	la::Matrix<double, P> out(2, 2, 0.0);
	la::Vector<double, P> work;
	a.Multiply(out, rhs.View(), work, la::MatrixOperation::None, 1.0, 0.0);
	EXPECT_NEAR(out(0, 0), 2.0, 1e-12);
	EXPECT_NEAR(out(1, 1), 3.0, 1e-12);
}

TEST(DriverTests, TridiagonalMoveAssignment)
{
	constexpr auto P = HostProvider();
	using Tdm = la::TridiagonalMatrix<double, P>;

	Tdm a({ { 0.0, 2.0, -1.0 }, { -1.0, 2.0, 0.0 } });
	Tdm b;
	b = std::move(a);
	EXPECT_EQ(b.Rows(), 2u);

	la::StridedTridiagonalMatrices<double, P> colA(2, 2);
	la::StridedTridiagonalMatrices<double, P> colB;
	colB = std::move(colA);
	EXPECT_EQ(colB.Matrices(), 2u);
}

TEST(DriverTests, QrSolverSolveWhenInvalid)
{
	constexpr auto P = HostProvider();
	la::QrSolver<la::Dynamic, double, P> solver;
	EXPECT_FALSE(solver.IsValid());
	la::Matrix<double, P> x(2, 1, 1.0);
	EXPECT_FALSE(solver.Solve(x));
}

TEST(DriverTests, RoutinesHostBatchedDotTransposeAndUnitStrideArgAbs)
{
	constexpr auto P = HostProvider();
	const std::vector<double> mat { 1.0, 2.0, 3.0, 4.0 };
	const std::vector<double> x { 1.0, 1.0 };
	std::vector<double> y(2, 0.0);
	la::routines::BatchedDot<P>(y.data(), 2, mat.data(), 2, 4, x.data(), 2, 2, 2, 1, la::MatrixOperation::Transpose, 1.0, 0.0);
	EXPECT_NEAR(y[0], 3.0, 1e-12);
	EXPECT_NEAR(y[1], 7.0, 1e-12);

	const std::vector<double> v { -5.0, 0.5, 3.0, -2.0 };
	EXPECT_EQ(la::routines::ArgAbsMin<P>(v.data(), v.size(), 1), 1);
	EXPECT_EQ(la::routines::ArgAbsMax<P>(v.data(), v.size(), 1), 0);
}

TEST(DriverTests, StaticSizedVectorAndMatrixExtents)
{
	constexpr auto P = HostProvider();
	la::Vector<double, P, 4> sv1(4, 1.0);
	la::Vector<double, P, 4> sv2(4, 2.0);
	EXPECT_EQ(la::CommonSize(sv1), 4u);
	EXPECT_NEAR(la::Dot(sv1, sv2), 8.0, 1e-12);

	la::DenseMatrix<double, P, la::MatrixLayout::ColumnMajor, 4, 4> smCol;
	la::DenseMatrix<double, P, la::MatrixLayout::RowMajor, 4, 4> smRow;
	EXPECT_EQ(la::CommonRows(smCol), 4u);
	EXPECT_EQ(la::CommonCols(smRow), 4u);

	la::Matrix<double, P> sq(3);
	sq.Fill(2.0);
	EXPECT_NEAR(sq.Sum(), 18.0, 1e-12);
}

TEST(DriverTests, ContiguousViewBracketOperators)
{
	constexpr auto P = HostProvider();
	std::vector<double> matBuf { 1.0, 2.0, 3.0, 4.0 };
	la::DenseMatrixView<double, P, la::MatrixLayout::ColumnMajor> matView(matBuf.data(), 2, 2, 1, 2);
	matView[2] = 9.0;
	const auto& cMatView = matView;
	EXPECT_DOUBLE_EQ(cMatView[2], 9.0);

	std::vector<double> tenBuf(8, 1.0);
	la::TensorView<double, P, la::TensorLayout::RowColSlice> tenView(tenBuf.data(), 2, 2, 2, 1, 2, 4);
	tenView[5] = 7.0;
	const auto& cTenView = tenView;
	EXPECT_DOUBLE_EQ(cTenView[5], 7.0);
}

TEST(DriverTests, SparseMatrixZeroNonZeroesGet)
{
	constexpr auto P = HostProvider();
	using Sm = la::SparseMatrix<double, P, la::SparseFormat::CSR>;
	Sm emptyNnz(std::vector<Sm::SparseKeyValueTriple> {}, 3, 3);
	const auto dense = emptyNnz.Get();
	EXPECT_EQ(dense.size(), 9u);
	EXPECT_DOUBLE_EQ(dense[0], 0.0);
}

TEST(DriverTests, QrSolveInvalidLdaReturnsFalse)
{
	constexpr auto P = HostProvider();
	std::vector<double> qrMat { 4.0, 1.0, 2.0, 3.0 };
	std::vector<double> tau { 0.0, 0.0 };
	std::vector<double> rhs { 1.0, 1.0 };
	std::uintptr_t workPtr = 0;
	std::size_t workSize = 0;
	// ldA = 1 < n = 2 triggers LAPACKE_dormqr info != 0 guard
	EXPECT_FALSE(la::routines::QrSolve<P>(qrMat.data(), 2, 1, rhs.data(), 1, 2, tau.data(), workPtr, workSize, la::MatrixOperation::None));
}

TEST(DriverTests, HostDeviceAliasesAndSolverDeductionGuides)
{
	la::host::Vector<double> v(3, 1.0);
	la::host::Matrix<double> A(3, 3);
	A(0, 0) = 4.0;
	A(0, 1) = 1.0;
	A(0, 2) = 0.0;
	A(1, 0) = 1.0;
	A(1, 1) = 3.0;
	A(1, 2) = 1.0;
	A(2, 0) = 0.0;
	A(2, 1) = 1.0;
	A(2, 2) = 2.0;

	la::host::Matrix<double> b(3, 1);
	b(0, 0) = 5.0;
	b(1, 0) = 5.0;
	b(2, 0) = 3.0;
	la::host::Matrix<double> x(3, 1);

	la::PluSolver plu(A);
	ASSERT_TRUE(plu.Solve(x, b));
	EXPECT_NEAR(x(0, 0), 1.0, 1e-12);

	la::QrSolver qr(A);
	ASSERT_TRUE(qr.Solve(x, b));
	EXPECT_NEAR(x(1, 0), 1.0, 1e-12);

	la::CholeskySolver chol(A);
	ASSERT_TRUE(chol.Solve(x, b));
	EXPECT_NEAR(x(2, 0), 1.0, 1e-12);

	la::SvdSolver svd(A);
	ASSERT_TRUE(svd.Solve(x, b));
	EXPECT_NEAR(x(0, 0), 1.0, 1e-12);

	using SpMat = la::host::SparseMatrix<double>;
	SpMat spA(std::vector<SpMat::SparseKeyValueTriple> { { 0, 0, 4.0 }, { 0, 1, 1.0 }, { 1, 0, 1.0 }, { 1, 1, 3.0 } }, 2, 2);
	la::host::Vector<double> sb(std::vector<double> { 5.0, 4.0 });
	la::host::Vector<double> sx(2, 0.0);

	la::sparse::CgSolver cg(spA, 50, 1e-12);
	ASSERT_TRUE(cg.Solve(sx, sb));
	EXPECT_NEAR(sx[0], 1.0, 1e-10);

	la::sparse::BiCgStabSolver bicg(spA, 50, 1e-12);
	ASSERT_TRUE(bicg.Solve(sx, sb));
	EXPECT_NEAR(sx[1], 1.0, 1e-10);

	la::host::Cube<double> c(2, 2, 2, 1.0);
	EXPECT_EQ(c.Slices(), 2u);
	la::host::TridiagonalMatrix<double> tdm({ { 0.0, 2.0, 0.0 }, { 0.0, 2.0, 0.0 } });
	la::TridiagonalSolver tdmSolver(tdm);
	EXPECT_NEAR(la::Dot(v, v), 3.0, 1e-12);

	la::device::Vector<double> dv(2, 1.0);
	EXPECT_EQ(dv.Size(), 2u);

	la::cpu::Vector<double> cv(2, 1.0);
	la::gpu::Vector<double> gv(2, 1.0);
	EXPECT_EQ(cv.Size(), 2u);
	EXPECT_EQ(gv.Size(), 2u);
}

TEST(DriverTests, SparseMatrixCscDotAndMultiply)
{
	using CscMat = la::host::SparseMatrix<double, la::SparseFormat::CSC>;
	const std::vector<CscMat::SparseKeyValueTriple> triples {
		{ 0, 0, 2.0 }, { 0, 2, 1.0 },
		{ 1, 1, 3.0 }, { 2, 0, -1.0 }, { 2, 2, 4.0 }
	};
	const CscMat csc(triples, 3, 3);
	const auto dense = csc.AsDense();

	const la::host::Vector<double> x(std::vector<double> { 1.0, 2.0, 3.0 });
	la::host::Vector<double> y(3, 0.0);
	la::host::Vector<double> work;

	csc.Dot(y, x.View(), work, la::MatrixOperation::None, 1.0, 0.0);
	const auto expectedNoOp = dense * x;
	for (std::size_t i = 0; i < 3; ++i)
		EXPECT_NEAR(y[i], expectedNoOp[i], 1e-12);

	csc.Dot(y, x.View(), work, la::MatrixOperation::Transpose, 1.0, 0.0);
	const auto expectedTrans = dense.TransposeView() * x;
	for (std::size_t i = 0; i < 3; ++i)
		EXPECT_NEAR(y[i], expectedTrans[i], 1e-12);

	la::host::Matrix<double> B(3, 2, 0.0);
	B(0, 0) = 1.0;
	B(1, 0) = 2.0;
	B(2, 0) = 3.0;
	B(0, 1) = -1.0;
	B(1, 1) = 0.5;
	B(2, 1) = 2.0;

	la::host::Matrix<double> C(3, 2, 0.0);
	csc.Multiply(C, B.View(), work, false, la::MatrixOperation::None, 1.0, 0.0);
	const auto expectedMat = dense * B;
	for (std::size_t r = 0; r < 3; ++r)
		for (std::size_t c = 0; c < 2; ++c)
			EXPECT_NEAR(C(r, c), expectedMat(r, c), 1e-12);

	csc.Multiply(C, B.View(), work, false, la::MatrixOperation::Transpose, 1.0, 0.0);
	const auto expectedMatTrans = dense.TransposeView() * B;
	for (std::size_t r = 0; r < 3; ++r)
		for (std::size_t c = 0; c < 2; ++c)
			EXPECT_NEAR(C(r, c), expectedMatTrans(r, c), 1e-12);
}
