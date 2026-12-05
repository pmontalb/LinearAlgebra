#ifndef LA_USE_CUDA
	#error "wrong setup"
#endif

#include "../../LinearAlgebra/LinearAlgebra.h"
#include "Routines/Device/Cuda/DeviceManager.cuh"

#include "IgnoreWarning.h"
__START_IGNORING_WARNINGS__
#include <gtest/gtest.h>
__STOP_IGNORING_WARNINGS__

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace
{
	template<typename VecT>
	concept CanIndex = requires(VecT& v) { v[0]; };

	template<typename MatT>
	concept CanCall2D = requires(MatT& m) { m(0, 0); };

	template<typename TenT>
	concept CanCall3D = requires(TenT& t) { t(0, 0, 0); };

	static_assert(!CanIndex<la::Vector<double, la::MemoryDomain::Device>>);
	static_assert(!CanIndex<la::VectorView<double, la::MemoryDomain::Device>>);
	static_assert(!CanCall2D<la::ColumnWiseMatrix<double, la::MemoryDomain::Device>>);
	static_assert(!CanCall2D<la::RowWiseMatrix<double, la::MemoryDomain::Device>>);
	static_assert(!CanCall3D<la::Cube<double, la::MemoryDomain::Device>>);

	template<typename RealT>
	constexpr RealT Tol() noexcept
	{
		if constexpr (std::is_same_v<RealT, float>)
			return RealT { 1e-3f };
		else
			return RealT { 1e-10 };
	}

	template<typename RealT>
	void RunCudaVectorTests()
	{
		constexpr auto D = la::MemoryDomain::Device;
		const auto n = 10;
		la::Vector<RealT, D> a(n);
		la::Vector<RealT, D> b(n);
		const std::vector<RealT> hA { 1, -2, 3, -4, 5, -6, 7, -8, 9, -10 };
		const std::vector<RealT> hB { 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 };
		a.CopyFrom(hA);
		b.CopyFrom(hB);

		EXPECT_NEAR(a.Sum(), RealT { -5 }, Tol<RealT>());
		EXPECT_NEAR(a.Minimum(), RealT { -10 }, Tol<RealT>());
		EXPECT_NEAR(a.Maximum(), RealT { 9 }, Tol<RealT>());
		EXPECT_NEAR(a.AbsoluteMinimum(), RealT { 1 }, Tol<RealT>());
		EXPECT_NEAR(a.AbsoluteMaximum(), RealT { 10 }, Tol<RealT>());
		EXPECT_EQ(a.AbsoluteMinimumIndex(), 0);
		EXPECT_EQ(a.AbsoluteMaximumIndex(), 9);
		EXPECT_NEAR(a.Dot(b), RealT { -10 }, Tol<RealT>());
		EXPECT_NEAR(a.EuclideanNorm(), std::sqrt(RealT { 385 }), Tol<RealT>());

		const auto c = a.Add(b, RealT { 3 });
		const auto hC = c.Get();
		for (std::size_t i = 0; i < n; ++i)
			EXPECT_NEAR(hC[i], hA[i] + RealT { 6 }, Tol<RealT>());

		la::Vector<RealT, D> prod(n);
		prod.CopyFrom(a);
		prod.ElementWiseProduct(b);
		const auto hProd = prod.Get();
		for (std::size_t i = 0; i < n; ++i)
			EXPECT_NEAR(hProd[i], hA[i] * hB[i], Tol<RealT>());

		la::Vector<RealT, D> ls(5);
		ls.LinSpace(RealT { 1 }, RealT { 5 });
		auto hLs = ls.Get();
		for (std::size_t i = 0; i < 5; ++i)
			EXPECT_NEAR(hLs[i], static_cast<RealT>(i + 1), Tol<RealT>());

		ls.Reciprocal();
		hLs = ls.Get();
		for (std::size_t i = 0; i < 5; ++i)
			EXPECT_NEAR(hLs[i], RealT { 1 } / static_cast<RealT>(i + 1), Tol<RealT>());

		la::Vector<RealT, D> rnd(64);
		rnd.RandomUniform(42u);
		const auto hRnd = rnd.Get();
		RealT sumRnd = 0;
		for (const RealT v : hRnd)
		{
			EXPECT_GE(v, RealT { 0 });
			EXPECT_LE(v, RealT { 1 });
			sumRnd += v;
		}
		EXPECT_GT(sumRnd, RealT { 0 });
	}

	template<typename RealT>
	void RunCudaMatrixTests()
	{
		constexpr auto D = la::MemoryDomain::Device;
		std::vector<RealT> hA(3 * 4);
		std::vector<RealT> hB(4 * 2);
		for (std::size_t r = 0; r < 3; ++r)
			for (std::size_t c = 0; c < 4; ++c)
				hA[r + c * 3] = static_cast<RealT>(r * 4 + c + 1);
		for (std::size_t r = 0; r < 4; ++r)
			for (std::size_t c = 0; c < 2; ++c)
				hB[r + c * 4] = static_cast<RealT>(r * 2 + c + 1);

		la::ColumnWiseMatrix<RealT, D> dA(3, 4);
		la::ColumnWiseMatrix<RealT, D> dB(4, 2);
		dA.CopyFrom(hA);
		dB.CopyFrom(hB);

		la::Vector<RealT, D> dx(4);
		dx.CopyFrom(std::vector<RealT> { 1, -1, 2, 0.5 });
		la::Vector<RealT, D> dy(3);
		la::Zero(dy);
		dA.Dot(dy, dx);
		const auto hy = dy.Get();
		EXPECT_NEAR(hy[0], RealT { 7 }, Tol<RealT>());
		EXPECT_NEAR(hy[1], RealT { 17 }, Tol<RealT>());
		EXPECT_NEAR(hy[2], RealT { 27 }, Tol<RealT>());

		la::ColumnWiseMatrix<RealT, D> dC(3, 2);
		la::Zero(dC);
		dA.Multiply(dC, dB);
		const auto hC = dC.Get();
		for (std::size_t i = 0; i < 3; ++i)
		{
			for (std::size_t j = 0; j < 2; ++j)
			{
				RealT ref = 0;
				for (std::size_t p = 0; p < 4; ++p)
					ref += hA[i + p * 3] * hB[p + j * 4];
				EXPECT_NEAR(hC[i + j * 3], ref, static_cast<RealT>(1e-3));
			}
		}
	}

	template<typename RealT>
	void RunCudaLuSolverTest()
	{
		constexpr auto D = la::MemoryDomain::Device;
		std::vector<RealT> hA(4 * 4);
		std::vector<RealT> hXtrue(4 * 2);
		for (std::size_t r = 0; r < 4; ++r)
		{
			for (std::size_t c = 0; c < 4; ++c)
				hA[r + c * 4] = (r == c) ? RealT { 10 } : static_cast<RealT>((r + c) % 3 + 1);
			hXtrue[r + 0 * 4] = static_cast<RealT>(r + 1);
			hXtrue[r + 1 * 4] = static_cast<RealT>(4 - r);
		}
		std::vector<RealT> hB(4 * 2, RealT { 0 });
		for (std::size_t r = 0; r < 4; ++r)
			for (std::size_t c = 0; c < 2; ++c)
				for (std::size_t p = 0; p < 4; ++p)
					hB[r + c * 4] += hA[r + p * 4] * hXtrue[p + c * 4];

		la::ColumnWiseMatrix<RealT, D> dA(4, 4);
		la::ColumnWiseMatrix<RealT, D> dB(4, 2);
		dA.CopyFrom(hA);
		dB.CopyFrom(hB);

		la::PluSolver<la::Dynamic, RealT, D> luSolver;
		EXPECT_TRUE(luSolver.Factor(dA));
		la::ColumnWiseMatrix<RealT, D> dXlu(4, 2);
		EXPECT_TRUE(luSolver.Solve(dXlu, dB));
		const auto hXlu = dXlu.Get();
		for (std::size_t r = 0; r < 4; ++r)
			for (std::size_t c = 0; c < 2; ++c)
				EXPECT_NEAR(hXlu[r + c * 4], hXtrue[r + c * 4], static_cast<RealT>(1e-3));
	}

	template<typename RealT>
	void RunCudaQrSolverTest()
	{
		constexpr auto D = la::MemoryDomain::Device;
		std::vector<RealT> hA(4 * 4);
		std::vector<RealT> hXtrue(4 * 2);
		for (std::size_t r = 0; r < 4; ++r)
		{
			for (std::size_t c = 0; c < 4; ++c)
				hA[r + c * 4] = (r == c) ? RealT { 10 } : static_cast<RealT>((r + c) % 3 + 1);
			hXtrue[r + 0 * 4] = static_cast<RealT>(r + 1);
			hXtrue[r + 1 * 4] = static_cast<RealT>(4 - r);
		}
		std::vector<RealT> hB(4 * 2, RealT { 0 });
		for (std::size_t r = 0; r < 4; ++r)
			for (std::size_t c = 0; c < 2; ++c)
				for (std::size_t p = 0; p < 4; ++p)
					hB[r + c * 4] += hA[r + p * 4] * hXtrue[p + c * 4];

		la::ColumnWiseMatrix<RealT, D> dA(4, 4);
		la::ColumnWiseMatrix<RealT, D> dB(4, 2);
		dA.CopyFrom(hA);
		dB.CopyFrom(hB);

		la::QrSolver<la::Dynamic, RealT, D> qrSolver;
		EXPECT_TRUE(qrSolver.Factor(dA));
		la::ColumnWiseMatrix<RealT, D> dXqr(4, 2);
		EXPECT_TRUE(qrSolver.Solve(dXqr, dB));
		const auto hXqr = dXqr.Get();
		for (std::size_t r = 0; r < 4; ++r)
			for (std::size_t c = 0; c < 2; ++c)
				EXPECT_NEAR(hXqr[r + c * 4], hXtrue[r + c * 4], static_cast<RealT>(1e-3));
	}
}	 // namespace

TEST(CudaBackendTests, FloatVectorOperations)
{
	RunCudaVectorTests<float>();
}

TEST(CudaBackendTests, FloatMatrixBlas)
{
	RunCudaMatrixTests<float>();
}

TEST(CudaBackendTests, FloatLuSolver)
{
	RunCudaLuSolverTest<float>();
}

TEST(CudaBackendTests, FloatQrSolver)
{
	RunCudaQrSolverTest<float>();
}

TEST(CudaBackendTests, DoubleVectorOperations)
{
	RunCudaVectorTests<double>();
}

TEST(CudaBackendTests, DoubleMatrixBlas)
{
	RunCudaMatrixTests<double>();
}

TEST(CudaBackendTests, DoubleLuSolver)
{
	RunCudaLuSolverTest<double>();
}

TEST(CudaBackendTests, DoubleQrSolver)
{
	RunCudaQrSolverTest<double>();
}

TEST(CudaBackendTests, PaddedAndStridedViews)
{
	constexpr auto D = la::MemoryDomain::Device;

	// CUDA ZeroPadding for Vector, Matrix, Tensor
	la::Vector<double, D, 3, 4> vp;
	vp.Fill(1.0);
	vp.ZeroPadding();

	la::Matrix<double, D, 2, 2, 4, 4> mp;
	mp.Fill(1.0);
	mp.ZeroPadding();

	la::Tensor<double, D, la::TensorLayout::RowColSlice, 2, 2, 2, 4, 4, 4> tp;
	tp.Fill(1.0);
	tp.ZeroPadding();

	// CUDA strided VectorView CopyFrom, Reciprocal, LinSpace
	la::Matrix<double, D> mat(3, 4);
	mat.Fill(2.0);
	auto rowView = mat.Row(0);
	la::Vector<double, D> src(4);
	src.LinSpace(1.0, 4.0);
	rowView.CopyFrom(src);
	rowView.CopyFrom(std::vector<double> { 2.0, 4.0, 6.0, 8.0 });
	rowView.Reciprocal();
	rowView.LinSpace(1.0, 4.0);
	const auto got = rowView.Get();
	EXPECT_NEAR(got[0], 1.0, 1e-10);
	EXPECT_NEAR(got[3], 4.0, 1e-10);

	// CUDA strided VectorView ops (VectorBase.tpp non-contiguous device paths)
	auto rowView2 = mat.Row(1);
	rowView2.Fill(2.0);
	rowView.CopyFrom(rowView2);
	rowView.AddEqual(rowView2);
	rowView.Scale(2.0);
	rowView.ElementWiseProduct(rowView2);
	rowView.RandomShufflePair(rowView2, 1);
	EXPECT_NEAR(rowView.Dot(rowView2), 128.0, 1e-10);
	EXPECT_GT(rowView.EuclideanNorm(), 0.0);
	EXPECT_GT(rowView.Sum(), 0.0);
	EXPECT_GT(rowView.Minimum(), 0.0);
	EXPECT_GT(rowView.Maximum(), 0.0);
	EXPECT_GT(rowView.AbsoluteMinimum(), 0.0);
	EXPECT_GT(rowView.AbsoluteMaximum(), 0.0);
	EXPECT_GE(rowView.AbsoluteMinimumIndex(), 0);
	EXPECT_GE(rowView.AbsoluteMaximumIndex(), 0);

	// CUDA non-contiguous MatrixView Dot, AddEqualBroadcast, KroneckerProduct, ScaleColumns
	la::Matrix<double, D> dMat(4, 4);
	dMat.Fill(1.0);
	auto dSub = dMat.SubMatrix(0, 2, 0, 2);
	la::Vector<double, D> dX(2);
	dX.Fill(2.0);
	auto dOut = dMat.Row(0).SubVector(0, 2);
	dSub.Dot(dOut, dX);
	dSub.AddEqualBroadcast(dX, true, 1.0);
	dSub.AddEqualBroadcast(dX, false, 1.0);
	la::Matrix<double, D>::KroneckerProduct(dSub, dX, dX);
	dSub.ScaleColumns(dX);
}

TEST(CudaBackendTests, Level1DispatchContiguousAndStrided)
{
	constexpr auto D = la::MemoryDomain::Device;

	// Contiguous float & double
	{
		la::Vector<double, D> x(4);
		la::Vector<double, D> y(4);
		x.CopyFrom(std::vector<double> { 1.0, -2.0, 3.0, -4.0 });
		y.CopyFrom(std::vector<double> { 2.0, 3.0, -1.0, 0.5 });

		EXPECT_NEAR(la::Dot(x, y), 1.0 * 2.0 + (-2.0) * 3.0 + 3.0 * (-1.0) + (-4.0) * 0.5, 1e-10);
		EXPECT_NEAR(la::AbsoluteSum(x), 10.0, 1e-10);
		EXPECT_NEAR(la::EuclideanNorm(x), std::sqrt(30.0), 1e-10);
		EXPECT_NEAR(la::EuclideanNormSquared(x), 30.0, 1e-10);

		la::Vector<double, D> z(4);
		la::Copy(z, x);
		la::ScaledMultiplyAddEqual(z, y, 2.0);
		const auto hZ = z.Get();
		EXPECT_NEAR(hZ[0], 5.0, 1e-10);
		EXPECT_NEAR(hZ[1], 4.0, 1e-10);
		EXPECT_NEAR(hZ[2], 1.0, 1e-10);
		EXPECT_NEAR(hZ[3], -3.0, 1e-10);

		la::Scale(z, -0.5);
		const auto hZ2 = z.Get();
		EXPECT_NEAR(hZ2[0], -2.5, 1e-10);

		la::ScaledMultiplyAdd(z, y, 2.0, 0.0);
		EXPECT_NEAR(z.Get()[0], 4.0, 1e-10);
		la::ScaledMultiplyAdd(z, x, 1.0, 0.5);
		EXPECT_NEAR(z.Get()[0], 3.0, 1e-10);

		// Explicit device::kernel and device::cblas dispatch
		la::device::kernel::ScaledMultiplyAddEqual(z.Data(), x.Data(), 1.0, z.Size());
		la::device::kernel::Scale(z.Data(), 2.0, z.Size());
		la::device::cblas::ScaledMultiplyAddEqual(z, x, -2.0);
		la::device::cblas::Scale(z, 0.5);
		EXPECT_NEAR(z.Get()[0], 3.0, 1e-10);
	}

	// Strided GPU VectorViews (rows of a column-major matrix)
	{
		la::ColumnWiseMatrix<float, D> mat(3, 4);
		mat.Fill(0.0f);
		auto r0 = mat.Row(0);
		auto r1 = mat.Row(1);
		r0.CopyFrom(std::vector<float> { 1.0f, -2.0f, 3.0f, -4.0f });
		r1.CopyFrom(std::vector<float> { 2.0f, 1.0f, 0.5f, -1.0f });

		EXPECT_NEAR(la::Dot(r0, r1), 1.0f * 2.0f + (-2.0f) * 1.0f + 3.0f * 0.5f + (-4.0f) * (-1.0f), 1e-4f);
		EXPECT_NEAR(la::AbsoluteSum(r0), 10.0f, 1e-4f);
		EXPECT_NEAR(la::EuclideanNorm(r0), std::sqrt(30.0f), 1e-4f);
		EXPECT_NEAR(la::EuclideanNormSquared(r0), 30.0f, 1e-4f);

		la::device::kernel::ScaledMultiplyAddEqual(r0.Data(), r1.Data(), 2.0f, r0.Size(), r0.Stride(), r1.Stride());
		la::device::kernel::Scale(r0.Data(), 0.5f, r0.Size(), r0.Stride());
		la::device::cblas::ScaledMultiplyAddEqual(r0, r1, -1.0f);
		la::device::cblas::Scale(r0, 2.0f);
		const auto hR0 = r0.Get();
		EXPECT_NEAR(hR0[0], 1.0f, 1e-4f);
		EXPECT_NEAR(hR0[1], -2.0f, 1e-4f);
		EXPECT_NEAR(hR0[2], 3.0f, 1e-4f);
		EXPECT_NEAR(hR0[3], -4.0f, 1e-4f);
	}
}

TEST(CudaBackendTests, DeviceManagerSynchronizeAndCheckErrors)
{
	EXPECT_TRUE(la::device::cuda::Synchronize());
	EXPECT_TRUE(la::device::cuda::CheckForErrors());
}

TEST(CudaBackendTests, ContiguousTensorViewBatchedMultiply)
{
	constexpr auto D = la::MemoryDomain::Device;
	using ViewD = la::TensorView<double, D, la::TensorLayout::RowColSlice>;

	la::Vector<double, D> bufLhs(8, 1.0);
	la::Vector<double, D> bufRhs(8, 2.0);
	la::Vector<double, D> bufOut(8, 0.0);

	ViewD lhsV(bufLhs.Data(), 2, 2, 2, 1, 2, 4);
	ViewD rhsV(bufRhs.Data(), 2, 2, 2, 1, 2, 4);
	ViewD outV(bufOut.Data(), 2, 2, 2, 1, 2, 4);

	lhsV.BatchedMultiply(outV, rhsV);
	EXPECT_NEAR(outV.Get()[0], 4.0, 1e-10);
	EXPECT_NEAR(outV.Sum(), 32.0, 1e-10);
}

TEST(CudaBackendTests, DeviceBlasLevel1EmptyVectorsAndZeroMatrix)
{
	constexpr auto D = la::MemoryDomain::Device;
	la::Vector<double, D> emptyA;
	la::Vector<double, D> emptyB;

	EXPECT_DOUBLE_EQ(la::device::cblas::Dot(emptyA, emptyB), 0.0);
	EXPECT_DOUBLE_EQ(la::device::cblas::EuclideanNorm(emptyA), 0.0);
	EXPECT_DOUBLE_EQ(la::device::cblas::AbsoluteSum(emptyA), 0.0);
	la::device::cblas::ScaledMultiplyAddEqual(emptyA, emptyB, 2.0);
	la::device::cblas::Scale(emptyA, 2.0);
	la::ScaledMultiplyAddEqual(emptyA, emptyB, 2.0);
	la::Scale(emptyA, 2.0);

	la::Vector<double, D> rawBuf(4, 5.0);
	la::DenseMatrixView<double, D, la::MatrixLayout::ColumnMajor> matView(rawBuf.Data(), 2, 2, 1, 2);
	la::Zero(matView);
	EXPECT_DOUBLE_EQ(matView.Sum(), 0.0);
}

TEST(CudaBackendTests, NonContiguousMatrixTransposeDot)
{
	constexpr auto D = la::MemoryDomain::Device;
	la::ColumnWiseMatrix<double, D> mat(3, 3);
	mat.CopyFrom(std::vector<double> { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0 });
	const auto sub = mat.SubMatrix(0, 2, 0, 2);
	la::ColumnWiseMatrix<double, D> rhsMat(2, 2, 1.0);
	const auto stridedX = rhsMat.Row(0);
	la::Vector<double, D> y(2, 0.0);
	sub.Dot(y, stridedX, la::MatrixOperation::Transpose);
	const auto hy = y.Get();
	EXPECT_NEAR(hy[0], 3.0, 1e-10);
	EXPECT_NEAR(hy[1], 9.0, 1e-10);
}

TEST(CudaBackendTests, SparseTensorViewTempHandleBatchedMultiply)
{
	constexpr auto D = la::MemoryDomain::Device;
	using St = la::SparseTensor<float, D>;

	std::vector<std::vector<St::SparseKeyValueTriple>> slices(2);
	slices[0].emplace_back(0, 0, 2.0f);
	slices[0].emplace_back(1, 1, 3.0f);
	slices[1].emplace_back(0, 0, 4.0f);
	slices[1].emplace_back(1, 1, 5.0f);
	St st(slices, 2, 2);

	// View has ThirdPartyHandle() == 0, exercising AllocateCsrHandle / FreeCsrHandle path
	la::SparseTensorView<const float, D> viewNoHandle(st.ValuesData(), st.InnerIndicesData(), st.OuterPointersData(), st.Rows(), st.Cols(), st.Matrices(), st.NonZeroes());
	la::Cube<float, D> rhs(2, 2, 2, 1.0f);
	la::Cube<float, D> out(2, 2, 2, 0.0f);
	la::Vector<float, D> work;
	viewNoHandle.BatchedMultiply(out, rhs.View(), work, false);
	EXPECT_NEAR(out.Get()[0], 2.0f, 1e-4f);
	EXPECT_NEAR(out.Get()[1], 3.0f, 1e-4f);
}

TEST(CudaBackendTests, DeviceBlasLevel2And3EmptyMatrices)
{
	constexpr auto D = la::MemoryDomain::Device;
	la::ColumnWiseMatrix<double, D> emptyA;
	la::ColumnWiseMatrix<double, D> emptyB;
	la::ColumnWiseMatrix<double, D> emptyC;
	la::Vector<double, D> emptyX;
	la::Vector<double, D> emptyY;

	la::device::cblas::Dot(emptyY, emptyA, emptyX);
	la::device::cblas::Multiply(emptyC, emptyA, emptyB);
	EXPECT_TRUE(emptyC.Empty());
}

TEST(CudaBackendTests, StridedZeroBetaAndLapackWrappers)
{
	constexpr auto D = la::MemoryDomain::Device;
	la::Matrix<double, D> matX(2, 3, 1.0);
	la::Matrix<double, D> matY(2, 3, 4.0);
	la::device::kernel::ScaledMultiplyAdd(matX.Data(), matY.Data(), 2.0, 0.0, 3, 2, 2);
	const auto hostX = matX.Get();
	EXPECT_NEAR(hostX[0], 8.0, 1e-12);
	EXPECT_NEAR(hostX[2], 8.0, 1e-12);

	la::Matrix<double, D> A(2, 2, 0.0);
	A.CopyFrom(std::vector<double> { 4.0, 1.0, 1.0, 3.0 });
	la::Vector<int, D> piv(2, 0);
	EXPECT_TRUE(la::routines::cuda::LuFactorization(A.Data(), 2, 2, piv.Data()));

	la::Matrix<double, D> Q(2, 2, 0.0);
	Q.CopyFrom(std::vector<double> { 1.0, 0.0, 0.0, 1.0 });
	la::Vector<double, D> tau(2, 0.0);
	std::uintptr_t workPtr = 0;
	std::size_t workSize = 0;
	EXPECT_TRUE(la::routines::cuda::QrFactorization(Q.Data(), 2, 2, tau.Data(), workPtr, workSize));
	if (workPtr != 0)
	{
		auto* p = reinterpret_cast<double*>(workPtr);
		la::routines::cuda::Free(p);
	}

	// Device Matrix & Tensor view coverage paths
	la::Matrix<double, D> mContig(2, 2, 2.0);
	auto mView = mContig.SubMatrix(0, 2, 0, 2);
	mView.Fill(4.0);
	mView.Reciprocal();
	mView.ElementWiseProduct(mContig);

	la::Matrix<double, D> mBig(4, 4, 2.0);
	auto mSub = mBig.SubMatrix(0, 2, 0, 2);
	la::Vector<double, D> vBig(4, 1.0);
	la::VectorView<double, D, la::Dynamic, la::Dynamic> vSub(vBig.Data(), 2, 2);
	EXPECT_EQ(vSub.Get().size(), 2u);
	la::Vector<double, D> vBig2(4, 2.0);
	la::VectorView<double, D, la::Dynamic, la::Dynamic> vSub2(vBig2.Data(), 2, 2);
	vSub.CopyFrom(vSub2);
	vSub.Fill(1.0);
	vSub.RandomUniform(1);
	vSub.RandomGaussian(1);
	vSub.RandomShuffle(1);
	vSub.RandomShufflePair(vSub2, 1);
	la::Matrix<double, D>::KroneckerProduct(mSub, vSub, vSub);
	EXPECT_EQ(mSub.ColumnWiseArgAbsMinimum().Size(), 2u);
	EXPECT_EQ(mSub.ColumnWiseArgAbsMaximum().Size(), 2u);
	auto mTransD = mBig.TransposeView();
	EXPECT_EQ(mTransD.ColumnWiseArgAbsMinimum().Size(), 4u);
	EXPECT_EQ(mTransD.ColumnWiseArgAbsMaximum().Size(), 4u);

	la::Cube<double, D> tA(2, 2, 2, 1.0);
	la::Cube<double, D> tB(2, 2, 2, 2.0);
	auto tView = tA.SubTensor(0, 2, 0, 2, 0, 2);
	tView.CopyFrom(tB.SubTensor(0, 2, 0, 2, 0, 2));
	tView.CopyFrom(std::vector<double>(8, 2.0));
	tView.Fill(2.0);
	tView.Reciprocal();
	tView.LinSpace(1.0, 8.0);
	tView.RandomUniform(7);
}
