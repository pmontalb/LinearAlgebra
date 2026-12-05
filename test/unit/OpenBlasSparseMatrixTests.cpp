
#ifndef LA_USE_OPEN_BLAS
	#error "wrong setup"
#endif

#include "SparseMatrixTestTemplate.h"
#include "Sparse/Blas/Level1.h"
#include "Sparse/Blas/Level2.h"
#include "Sparse/Blas/Level3.h"
#include "Sparse/Solvers/BiCgStabSolver.h"
#include "Sparse/Solvers/CgSolver.h"
#include "Sparse/Lapack/Lapack.h"
#include "Sparse/Solvers/BiCgStabSolver.h"
#include "Sparse/Solvers/CgSolver.h"
#include "Sparse/Vector/SparseVector.h"
#include "IgnoreWarning.h"

#include <cmath>
#include <vector>

using OpenBlasType = std::integral_constant<int, static_cast<int>(la::MemoryDomain::Host)>;

#ifdef __clang__
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wused-but-marked-unused")
#endif

INSTANTIATE_TYPED_TEST_SUITE_P(OpenBlas, SparseMatrixTests, OpenBlasType, );

#ifdef __clang__
__STOP_IGNORING_WARNINGS__
#endif

TEST(HostSparseMatrixTests, RectangularDotAndMultiplyCsrAndCsc)
{
	constexpr auto P = la::MemoryDomain::Host;
	using CsrD = la::SparseMatrix<double, P, la::SparseFormat::CSR>;
	using CscD = la::SparseMatrix<double, P, la::SparseFormat::CSC>;
	using CsrF = la::SparseMatrix<float, P, la::SparseFormat::CSR>;

	// Rectangular 6 x 12 matrix with >= 8 non-zeros per row (exercises simd::Gather in CsrSpMv for both float & double)
	constexpr std::size_t nRows = 6;
	constexpr std::size_t nCols = 12;
	std::vector<la::SparseKeyValueTriple<double>> triplesD;
	std::vector<la::SparseKeyValueTriple<float>> triplesF;
	for (std::size_t r = 0; r < nRows; ++r)
	{
		for (std::size_t k = 0; k < 9; ++k)
		{
			const std::size_t c = (r + k) % nCols;
			const double v = 1.0 + 0.25 * static_cast<double>(r) - 0.1 * static_cast<double>(k);
			triplesD.emplace_back(r, c, v);
			triplesF.emplace_back(r, c, static_cast<float>(v));
		}
	}

	const CsrD csrD(triplesD, nRows, nCols);
	const CscD cscD = csrD.ConvertFormat<la::SparseFormat::CSC>();
	const CsrD csrRoundTrip = cscD.ConvertFormat<la::SparseFormat::CSR>();
	const CsrD csrSame = csrD.ConvertFormat<la::SparseFormat::CSR>();
	const auto denseD = csrD.AsDense();

	EXPECT_EQ(cscD.Rows(), nRows);
	EXPECT_EQ(cscD.Cols(), nCols);
	EXPECT_EQ(cscD.NonZeroes(), csrD.NonZeroes());
	EXPECT_EQ(cscD.Get(), csrD.Get());
	EXPECT_EQ(csrRoundTrip.Get(), csrD.Get());
	EXPECT_EQ(csrSame.Get(), csrD.Get());

	// SpMV: Non-transpose & Transpose, beta = 0, beta = 1, beta = 2.0, alpha = 0
	const auto xCol = la::LinSpace<double, P>(1.0, 3.0, nCols);
	const auto xRow = la::LinSpace<double, P>(-1.0, 2.0, nRows);
	const auto refY = denseD * xCol;
	const auto refYt = denseD.Dot(xRow, la::MatrixOperation::Transpose);

	const auto yCsr = csrD * xCol;
	const auto yCsc = cscD * xCol;
	const auto ytCsr = csrD.Dot(xRow, la::MatrixOperation::Transpose);
	const auto ytCsc = cscD.Dot(xRow, la::MatrixOperation::Transpose);
	for (std::size_t i = 0; i < nRows; ++i)
	{
		EXPECT_NEAR(yCsr[i], refY[i], 1e-12);
		EXPECT_NEAR(yCsc[i], refY[i], 1e-12);
	}
	for (std::size_t i = 0; i < nCols; ++i)
	{
		EXPECT_NEAR(ytCsr[i], refYt[i], 1e-12);
		EXPECT_NEAR(ytCsc[i], refYt[i], 1e-12);
	}

	// beta = 1 and beta = 2.5 (both None and Transpose)
	la::Vector<double, P> yAccum(nRows, 2.0);
	csrD.Dot(yAccum, xCol, la::MatrixOperation::None, 1.5, 1.0);
	for (std::size_t i = 0; i < nRows; ++i)
		EXPECT_NEAR(yAccum[i], 2.0 + 1.5 * refY[i], 1e-12);

	la::Vector<double, P> yScaled(nRows, 2.0);
	csrD.Dot(yScaled, xCol, la::MatrixOperation::None, 1.5, 2.5);
	for (std::size_t i = 0; i < nRows; ++i)
		EXPECT_NEAR(yScaled[i], 2.5 * 2.0 + 1.5 * refY[i], 1e-12);

	la::Vector<double, P> ytAccum(nCols, 3.0);
	csrD.Dot(ytAccum, xRow, la::MatrixOperation::Transpose, 2.0, 0.5);
	for (std::size_t i = 0; i < nCols; ++i)
		EXPECT_NEAR(ytAccum[i], 0.5 * 3.0 + 2.0 * refYt[i], 1e-12);

	la::Vector<double, P> ytZeroAlpha(nCols, 4.0);
	csrD.Dot(ytZeroAlpha, xRow, la::MatrixOperation::Transpose, 0.0, 1.0);
	for (std::size_t i = 0; i < nCols; ++i)
		EXPECT_DOUBLE_EQ(ytZeroAlpha[i], 4.0);

	// Float SpMV (exercises AVX2 8-wide float Gather)
	const CsrF csrF(triplesF, nRows, nCols);
	const auto xColF = la::LinSpace<float, P>(1.0F, 3.0F, nCols);
	const auto yF = csrF * xColF;
	const auto refYF = csrF.AsDense() * xColF;
	for (std::size_t i = 0; i < nRows; ++i)
		EXPECT_NEAR(yF[i], refYF[i], 1e-5F);

	// SpMM: 6x12 * 12x6 (4-col block + 2-col tail), beta = 0, 1, 2
	const auto B = la::LinSpace<double, P>(0.5, 2.5, nCols, 6);
	const auto refMM = denseD * B;
	const auto mmCsr = csrD * B;
	const auto mmCsc = cscD * B;
	for (std::size_t j = 0; j < 6; ++j)
	{
		for (std::size_t i = 0; i < nRows; ++i)
		{
			EXPECT_NEAR(mmCsr(i, j), refMM(i, j), 1e-12);
			EXPECT_NEAR(mmCsc(i, j), refMM(i, j), 1e-12);
		}
	}

	la::Matrix<double, P> mmBeta1(nRows, 6, 1.0);
	csrD.Multiply(mmBeta1, B, la::MatrixOperation::None, 2.0, 1.0);
	la::Matrix<double, P> mmBeta2(nRows, 6, 1.0);
	csrD.Multiply(mmBeta2, B, la::MatrixOperation::None, 2.0, 3.0);
	for (std::size_t j = 0; j < 6; ++j)
	{
		for (std::size_t i = 0; i < nRows; ++i)
		{
			EXPECT_NEAR(mmBeta1(i, j), 1.0 + 2.0 * refMM(i, j), 1e-12);
			EXPECT_NEAR(mmBeta2(i, j), 3.0 + 2.0 * refMM(i, j), 1e-12);
		}
	}

	// SpMM Transpose: (6x12)^T * (6x5) = 12x5
	const auto Bt = la::LinSpace<double, P>(-1.0, 1.0, nRows, 5);
	const auto refMMt = denseD.Multiply(Bt, la::MatrixOperation::Transpose);
	const auto mmCsrT = csrD.Multiply(Bt, la::MatrixOperation::Transpose);
	for (std::size_t j = 0; j < 5; ++j)
		for (std::size_t i = 0; i < nCols; ++i)
			EXPECT_NEAR(mmCsrT(i, j), refMMt(i, j), 1e-12);
}

TEST(HostSparseMatrixTests, SpGemmCsrAndCsc)
{
	constexpr auto P = la::MemoryDomain::Host;
	using CsrD = la::SparseMatrix<double, P, la::SparseFormat::CSR>;
	using CscD = la::SparseMatrix<double, P, la::SparseFormat::CSC>;

	// A (4 x 5) * B (5 x 3) = C (4 x 3)
	const std::vector<la::SparseKeyValueTriple<double>> aTriples {
		{ 0, 0, 1.0 }, { 0, 2, 2.0 }, { 0, 4, -1.0 },
		{ 1, 1, 3.0 }, { 1, 3, 4.0 },
		{ 2, 0, -2.0 }, { 2, 2, 1.0 },
		{ 3, 4, 5.0 }
	};
	const std::vector<la::SparseKeyValueTriple<double>> bTriples {
		{ 0, 0, 2.0 }, { 0, 2, 1.0 },
		{ 1, 1, -1.0 },
		{ 2, 0, 4.0 }, { 2, 1, 3.0 },
		{ 3, 2, 2.0 },
		{ 4, 0, 1.0 }, { 4, 2, -2.0 }
	};

	const CsrD aCsr(aTriples, 4, 5);
	const CsrD bCsr(bTriples, 5, 3);
	const CscD aCsc = aCsr.ConvertFormat<la::SparseFormat::CSC>();
	const CscD bCsc = bCsr.ConvertFormat<la::SparseFormat::CSC>();

	const auto refDense = aCsr.AsDense() * bCsr.AsDense();

	const auto c1 = aCsr * bCsr;
	const auto c2 = aCsr * bCsc;
	const auto c3 = aCsc * bCsr;
	const auto c4 = aCsc * bCsc;
	const auto c5 = aCsr.View() * bCsr.View();

	EXPECT_EQ(c1.Rows(), 4u);
	EXPECT_EQ(c1.Cols(), 3u);
	for (const auto& mat : { c1.AsDense(), c2.AsDense(), c3.AsDense(), c4.AsDense(), c5.AsDense() })
	{
		for (std::size_t j = 0; j < 3; ++j)
			for (std::size_t i = 0; i < 4; ++i)
				EXPECT_NEAR(mat(i, j), refDense(i, j), 1e-12);
	}

	// Empty matrix format conversion and SpGEMM edge cases
	const CsrD emptyMat;
	const auto emptyCsc = emptyMat.ConvertFormat<la::SparseFormat::CSC>();
	EXPECT_EQ(emptyCsc.Rows(), 0u);
	EXPECT_EQ(emptyCsc.Cols(), 0u);
	const auto emptyProd = emptyMat * emptyMat;
	EXPECT_EQ(emptyProd.Rows(), 0u);
	EXPECT_EQ(emptyProd.Cols(), 0u);

	// Zero-nnz non-empty matrix conversion & Get()
	const CsrD zeroMat({}, 3, 4);
	const auto zeroDense = zeroMat.Get();
	EXPECT_EQ(zeroDense.size(), 12u);
	EXPECT_DOUBLE_EQ(zeroDense[0], 0.0);
	const auto zeroCsc = zeroMat.ConvertFormat<la::SparseFormat::CSC>();
	EXPECT_EQ(zeroCsc.Rows(), 3u);
	EXPECT_EQ(zeroCsc.Cols(), 4u);
	EXPECT_EQ(zeroCsc.NonZeroes(), 0u);

	// 0x0 matrix construction & copy/move self-assignment
	const CsrD zeroDimMat({}, 0, 0);
	EXPECT_EQ(zeroDimMat.Rows(), 0u);
	CsrD selfMat(aTriples, 4, 5);
	auto& selfMatRef = selfMat;
	selfMat = selfMatRef;
	selfMat = std::move(selfMatRef);
	EXPECT_EQ(selfMat.NonZeroes(), aCsr.NonZeroes());

	// Transpose CsrSpMv with a zero element in x (hits ax == 0 skip)
	la::Vector<double, P> xWithZero(4, 0.0);
	xWithZero[1] = 2.0;
	const auto ytSkip = aCsr.Dot(xWithZero, la::MatrixOperation::Transpose);
	const auto ytSkipRef = aCsr.AsDense().Dot(xWithZero, la::MatrixOperation::Transpose);
	for (std::size_t i = 0; i < 5; ++i)
		EXPECT_NEAR(ytSkip[i], ytSkipRef[i], 1e-12);

	// Free-function la::sparse::{Axpy, Dot, Multiply} dispatch (including empty SparseVector)
	la::Vector<double, P> z(5, 1.0);
	const la::SparseVector<double, P> emptySv({}, 5);
	la::sparse::Axpy(z, emptySv, 2.0);
	EXPECT_DOUBLE_EQ(z[0], 1.0);
	const la::SparseVector<double, P> sv({ { 1, 2.0 }, { 4, -3.0 } }, 5);
	la::sparse::Axpy(z, sv, 2.0);
	EXPECT_DOUBLE_EQ(z[0], 1.0);
	EXPECT_DOUBLE_EQ(z[1], 5.0);
	EXPECT_DOUBLE_EQ(z[4], -5.0);

	la::Vector<double, P> spmvOut(4, 0.0);
	la::sparse::Dot(spmvOut, aCsr, z);
	const auto refSpmv = aCsr.AsDense() * z;
	for (std::size_t i = 0; i < 4; ++i)
		EXPECT_NEAR(spmvOut[i], refSpmv[i], 1e-12);

	const auto denseB = la::LinSpace<double, P>(1.0, 2.0, 5, 3);
	la::Matrix<double, P> spmmOut(4, 3, 0.0);
	la::sparse::Multiply(spmmOut, aCsr, denseB);
	const auto refSpmm = aCsr.AsDense() * denseB;
	for (std::size_t j = 0; j < 3; ++j)
		for (std::size_t i = 0; i < 4; ++i)
			EXPECT_NEAR(spmmOut(i, j), refSpmm(i, j), 1e-12);

	const auto spgemmFree = la::sparse::Multiply(aCsr, bCsr);
	EXPECT_EQ(spgemmFree.Get(), c1.Get());

	// Npy++ serialization round-trip (CSR, CSC, and empty)
	const auto tmpPath = std::filesystem::temp_directory_path() / "la_test_sparse_mat.npz";
	aCsr.View().ToBinaryFile(tmpPath);
	CsrD loadedCsr;
	loadedCsr.FromBinaryFile(tmpPath);
	EXPECT_EQ(loadedCsr.Rows(), aCsr.Rows());
	EXPECT_EQ(loadedCsr.Cols(), aCsr.Cols());
	EXPECT_EQ(loadedCsr.Get(), aCsr.Get());

	aCsc.ToBinaryFile(tmpPath);
	CscD loadedCsc;
	loadedCsc.FromBinaryFile(tmpPath);
	EXPECT_EQ(loadedCsc.Rows(), aCsc.Rows());
	EXPECT_EQ(loadedCsc.Cols(), aCsc.Cols());
	EXPECT_EQ(loadedCsc.Get(), aCsc.Get());

	emptyMat.ToBinaryFile(tmpPath);
	loadedCsr.FromBinaryFile(tmpPath);
	EXPECT_EQ(loadedCsr.Rows(), 0u);
	EXPECT_EQ(loadedCsr.NonZeroes(), 0u);
	std::filesystem::remove(tmpPath);
}

TEST(HostSparseMatrixTests, IterativeSolverCg)
{
	constexpr auto P = la::MemoryDomain::Host;
	using CsrD = la::SparseMatrix<double, P, la::SparseFormat::CSR>;

	// 1D Laplacian SPD tridiagonal matrix (N = 20): 4 on diag, -1 on off-diags
	constexpr std::size_t n = 20;
	std::vector<la::SparseKeyValueTriple<double>> spdTriples;
	for (std::size_t i = 0; i < n; ++i)
	{
		spdTriples.emplace_back(i, i, 4.0);
		if (i > 0)
			spdTriples.emplace_back(i, i - 1, -1.0);
		if (i + 1 < n)
			spdTriples.emplace_back(i, i + 1, -1.0);
	}
	const CsrD spdA(spdTriples, n, n);
	const auto xTrue = la::LinSpace<double, P>(1.0, 5.0, n);
	const auto bSpd = spdA * xTrue;

	// Free-function la::sparse::cg::Solve
	la::Vector<double, P> xCg(n, 0.0);
	const auto cgRes = la::sparse::cg::Solve(xCg, spdA, bSpd, 200, 1e-12);
	EXPECT_TRUE(cgRes.converged);
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(xCg[i], xTrue[i], 1e-10);

	// CgSolver with multi-RHS matrix (out-of-place and in-place)
	la::sparse::CgSolver<double, P> cgSolver(200, 1e-12);
	EXPECT_TRUE(cgSolver.Factor(spdA));
	la::Matrix<double, P> rhsMat(n, 2);
	rhsMat.Column(0).CopyFrom(bSpd);
	rhsMat.Column(1).CopyFrom(bSpd);
	rhsMat.Column(1).Scale(2.0);
	la::Matrix<double, P> solCgMat(n, 2, 0.0);
	EXPECT_TRUE(cgSolver.Solve(solCgMat, rhsMat));
	for (std::size_t i = 0; i < n; ++i)
	{
		EXPECT_NEAR(solCgMat(i, 0), xTrue[i], 1e-10);
		EXPECT_NEAR(solCgMat(i, 1), 2.0 * xTrue[i], 1e-10);
	}
	la::Matrix<double, P> inPlaceCg(rhsMat);
	EXPECT_TRUE(cgSolver.Solve(inPlaceCg));
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(inPlaceCg(i, 0), xTrue[i], 1e-10);

	// Row-major multi-RHS matrix
	la::RowWiseMatrix<double, P> rhsRow(n, 2);
	rhsRow.Column(0).CopyFrom(bSpd);
	rhsRow.Column(1).CopyFrom(bSpd);
	la::RowWiseMatrix<double, P> solRow(n, 2, 0.0);
	EXPECT_TRUE(cgSolver.Solve(solRow, rhsRow));
	EXPECT_TRUE(cgSolver.Solve(rhsRow));
	for (std::size_t i = 0; i < n; ++i)
	{
		EXPECT_NEAR(solRow(i, 0), xTrue[i], 1e-10);
		EXPECT_NEAR(rhsRow(i, 0), xTrue[i], 1e-10);
	}

	// Edge cases & breakdown paths
	EXPECT_TRUE(la::host::kernel::ConjugateGradient<double>(nullptr, nullptr, nullptr, nullptr, 0, nullptr).converged);
	EXPECT_TRUE(la::host::kernel::ConjugateGradient<double>(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr).converged);

	la::Vector<double, P> zeroB(n, 0.0);
	la::Vector<double, P> xOut(n, 3.0);
	EXPECT_TRUE(la::sparse::cg::Solve(xOut, spdA, zeroB).converged);
	EXPECT_DOUBLE_EQ(xOut[0], 0.0);

	la::Vector<double, P> xInitSpd(xTrue);
	EXPECT_TRUE(la::sparse::cg::Solve(xInitSpd, spdA, bSpd, 10, 1e-12).converged);

	la::Vector<double, P> xOne(n, 0.0);
	EXPECT_FALSE(la::sparse::cg::Solve(xOne, spdA, bSpd, 1, 1e-15).converged);

	const CsrD zeroA({}, 2, 2);
	la::Vector<double, P> b2(2, 1.0);
	la::Vector<double, P> x2(2, 0.0);
	EXPECT_FALSE(la::sparse::cg::Solve(x2, zeroA, b2, 5, 1e-12).converged);

	const CsrD indefA({ { 0, 0, 1.0 }, { 0, 1, 1.0 }, { 1, 0, 1.0 }, { 1, 1, -1.0 } }, 2, 2);
	x2.Fill(0.0);
	EXPECT_FALSE(la::sparse::cg::Solve(x2, indefA, b2, 5, 1e-12).converged);

	la::sparse::CgSolver<double, P> cgCls(spdA, 200, 1e-12);
	EXPECT_TRUE(cgCls.IsValid());
	la::Vector<double, P> xCls(n, 0.0);
	EXPECT_TRUE(cgCls.Solve(xCls, bSpd));
	la::Vector<double, P> xInPlace(bSpd);
	EXPECT_TRUE(cgCls.Solve(xInPlace));
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(xInPlace[i], xTrue[i], 1e-10);

	const CsrD emptySpd;
	la::sparse::CgSolver<double, P> invalidCg(emptySpd);
	EXPECT_FALSE(invalidCg.IsValid());
	EXPECT_FALSE(invalidCg.Solve(xCls, bSpd));
	EXPECT_FALSE(invalidCg.Solve(xInPlace));
}

TEST(HostSparseMatrixTests, IterativeSolverBiCgStab)
{
	constexpr auto P = la::MemoryDomain::Host;
	using CsrD = la::SparseMatrix<double, P, la::SparseFormat::CSR>;

	constexpr std::size_t n = 20;
	const auto xTrue = la::LinSpace<double, P>(1.0, 5.0, n);
	std::vector<la::SparseKeyValueTriple<double>> nonSymTriples;
	for (std::size_t i = 0; i < n; ++i)
	{
		nonSymTriples.emplace_back(i, i, 5.0 + 0.1 * static_cast<double>(i));
		if (i > 0)
			nonSymTriples.emplace_back(i, i - 1, -1.5);
		if (i + 1 < n)
			nonSymTriples.emplace_back(i, i + 1, 0.75);
		if (i + 3 < n)
			nonSymTriples.emplace_back(i, i + 3, -0.25);
	}
	const CsrD nonSymA(nonSymTriples, n, n);
	const auto bNonSym = nonSymA * xTrue;

	la::Vector<double, P> xBiCg(n, 0.0);
	const auto biCgRes = la::sparse::bicgstab::Solve(xBiCg, nonSymA, bNonSym, 200, 1e-12);
	EXPECT_TRUE(biCgRes.converged);
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(xBiCg[i], xTrue[i], 1e-10);

	la::Vector<double, P> xUnified(n, 0.0);
	EXPECT_TRUE(la::sparse::Solve(xUnified, nonSymA, bNonSym));
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(xUnified[i], xTrue[i], 1e-6);

	la::sparse::BiCgStabSolver<double, P> biCgSolver(200, 1e-12);
	EXPECT_TRUE(biCgSolver.Factor(nonSymA));
	la::Matrix<double, P> solBiCgMat(n, 1, 0.0);
	EXPECT_TRUE(biCgSolver.Solve(solBiCgMat, bNonSym.AsMatrix()));
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(solBiCgMat(i, 0), xTrue[i], 1e-10);
	la::Matrix<double, P> inPlaceBiCg(n, 1);
	inPlaceBiCg.Column(0).CopyFrom(bNonSym);
	EXPECT_TRUE(biCgSolver.Solve(inPlaceBiCg));
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(inPlaceBiCg(i, 0), xTrue[i], 1e-10);

	la::RowWiseMatrix<double, P> biRhsRow(n, 1);
	biRhsRow.Column(0).CopyFrom(bNonSym);
	la::RowWiseMatrix<double, P> biSolRow(n, 1, 0.0);
	EXPECT_TRUE(biCgSolver.Solve(biSolRow, biRhsRow));
	EXPECT_TRUE(biCgSolver.Solve(biRhsRow));
	for (std::size_t i = 0; i < n; ++i)
	{
		EXPECT_NEAR(biSolRow(i, 0), xTrue[i], 1e-10);
		EXPECT_NEAR(biRhsRow(i, 0), xTrue[i], 1e-10);
	}

	// Edge cases & breakdown paths
	EXPECT_TRUE(la::host::kernel::BiCgStab<double>(nullptr, nullptr, nullptr, nullptr, 0, nullptr).converged);
	EXPECT_TRUE(la::host::kernel::BiCgStab<double>(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr).converged);

	la::Vector<double, P> zeroB(n, 0.0);
	la::Vector<double, P> xOut(n, 3.0);
	EXPECT_TRUE(la::sparse::bicgstab::Solve(xOut, nonSymA, zeroB).converged);
	EXPECT_DOUBLE_EQ(xOut[0], 0.0);

	la::Vector<double, P> xInitNs(xTrue);
	EXPECT_TRUE(la::sparse::bicgstab::Solve(xInitNs, nonSymA, bNonSym, 10, 1e-12).converged);

	la::Vector<double, P> xOne(n, 0.0);
	EXPECT_FALSE(la::sparse::bicgstab::Solve(xOne, nonSymA, bNonSym, 1, 1e-15).converged);

	la::Vector<double, P> b2(2, 1.0);
	la::Vector<double, P> x2(2, 0.0);
	const CsrD skewA({ { 0, 1, 1.0 }, { 1, 0, -1.0 } }, 2, 2);
	la::Vector<double, P> bSkew(2, 0.0);
	bSkew[0] = 1.0;
	EXPECT_FALSE(la::sparse::bicgstab::Solve(x2, skewA, bSkew, 5, 1e-12).converged);

	const CsrD ttZeroA({ { 0, 0, 1.0 }, { 0, 1, 1.0 } }, 2, 2);
	x2.Fill(0.0);
	EXPECT_FALSE(la::sparse::bicgstab::Solve(x2, ttZeroA, b2, 5, 1e-12).converged);

	const CsrD omegaZeroA({ { 0, 0, 1.0 }, { 0, 1, 2.0 }, { 1, 0, -2.0 } }, 2, 2);
	la::Vector<double, P> bOmega(2, 0.0);
	bOmega[0] = 1.0;
	x2.Fill(0.0);
	EXPECT_FALSE(la::sparse::bicgstab::Solve(x2, omegaZeroA, bOmega, 5, 1e-12).converged);

	const CsrD rhoZeroA({ { 0, 0, 1.0 }, { 1, 0, 1.0 }, { 1, 1, 1.0 }, { 1, 2, 1.0 }, { 2, 0, 1.0 }, { 2, 2, 3.0 } }, 3, 3);
	la::Vector<double, P> b3(3, 0.0);
	b3[0] = 1.0;
	la::Vector<double, P> x3(3, 0.0);
	EXPECT_FALSE(la::sparse::bicgstab::Solve(x3, rhoZeroA, b3, 5, 1e-12).converged);

	la::sparse::BiCgStabSolver<double, P> biCls(nonSymA, 200, 1e-12);
	EXPECT_TRUE(biCls.IsValid());
	la::Vector<double, P> xCls(n, 0.0);
	EXPECT_TRUE(biCls.Solve(xCls, bNonSym));
	la::Vector<double, P> xInPlace(bNonSym);
	EXPECT_TRUE(biCls.Solve(xInPlace));
	for (std::size_t i = 0; i < n; ++i)
		EXPECT_NEAR(xInPlace[i], xTrue[i], 1e-10);

	const CsrD emptySpd;
	la::sparse::BiCgStabSolver<double, P> invalidBi(emptySpd);
	EXPECT_FALSE(invalidBi.IsValid());
	EXPECT_FALSE(invalidBi.Solve(xCls, bNonSym));
	EXPECT_FALSE(invalidBi.Solve(xInPlace));
}
