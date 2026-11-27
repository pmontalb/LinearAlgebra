
#ifndef LA_USE_OPEN_BLAS
	#error "wrong setup"
#endif

#include "Routines/Host/Kernels/Sparse/Sparse.h"
#include "SparseVectorTestTemplate.h"
#include "IgnoreWarning.h"

#include <Simd.h>

#include <array>
#include <vector>

using OpenBlasType = std::integral_constant<int, static_cast<int>(la::Provider::OpenBlas)>;

#ifdef __clang__
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wused-but-marked-unused")
#endif

INSTANTIATE_TYPED_TEST_SUITE_P(OpenBlas, SparseVectorTests, OpenBlasType, );

#ifdef __clang__
__STOP_IGNORING_WARNINGS__
#endif

TEST(HostSparseKernelTests, SparseAxpyAndSimdGatherScatter)
{
	// Empty / zero-alpha early exits
	std::vector<double> zEmpty { 1.0, 2.0 };
	std::vector<double> valsEmpty { 5.0 };
	std::vector<int> idxEmpty { 0 };
	la::host::kernel::SparseAxpy(zEmpty.data(), valsEmpty.data(), idxEmpty.data(), 0, 2.0);
	la::host::kernel::SparseAxpy(zEmpty.data(), valsEmpty.data(), idxEmpty.data(), 1, 0.0);
	EXPECT_DOUBLE_EQ(zEmpty[0], 1.0);
	EXPECT_DOUBLE_EQ(zEmpty[1], 2.0);

	// Double SparseAxpy with unrolled body + tail (nnz = 7)
	std::vector<double> zD(20, 1.0);
	const std::vector<int> idx { 0, 2, 5, 7, 11, 14, 19 };
	const std::vector<double> valsD { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0 };
	la::host::kernel::SparseAxpy(zD.data(), valsD.data(), idx.data(), idx.size(), 2.5);
	for (std::size_t i = 0; i < idx.size(); ++i)
		EXPECT_DOUBLE_EQ(zD[static_cast<std::size_t>(idx[i])], 1.0 + 2.5 * valsD[i]);
	EXPECT_DOUBLE_EQ(zD[1], 1.0);
	EXPECT_DOUBLE_EQ(zD[18], 1.0);

	// Float SparseAxpy
	std::vector<float> zF(20, 1.0F);
	const std::vector<float> valsF { 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F };
	la::host::kernel::SparseAxpy(zF.data(), valsF.data(), idx.data(), idx.size(), 2.0F);
	for (std::size_t i = 0; i < idx.size(); ++i)
		EXPECT_FLOAT_EQ(zF[static_cast<std::size_t>(idx[i])], 1.0F + 2.0F * valsF[i]);

	// Int SparseAxpy
	std::vector<int> zI(20, 3);
	const std::vector<int> valsI { 1, 2, 3, 4, 5, 6, 7 };
	la::host::kernel::SparseAxpy(zI.data(), valsI.data(), idx.data(), idx.size(), 4);
	for (std::size_t i = 0; i < idx.size(); ++i)
		EXPECT_EQ(zI[static_cast<std::size_t>(idx[i])], 3 + 4 * valsI[i]);

	// simd::Gather & simd::Scatter (double, float, and Lanes == 1)
	{
		constexpr std::size_t dLanes = simd::LaneCount<double>();
		std::array<int, dLanes> gIdx {};
		for (std::size_t k = 0; k < dLanes; ++k)
			gIdx[k] = static_cast<int>(k * 2 + 1);
		const auto pD = simd::Gather<double, dLanes>(zD.data(), gIdx.data());
		std::vector<double> dstD(20, 0.0);
		simd::Scatter<double, dLanes>(dstD.data(), gIdx.data(), pD);
		for (std::size_t k = 0; k < dLanes; ++k)
			EXPECT_DOUBLE_EQ(dstD[static_cast<std::size_t>(gIdx[k])], zD[static_cast<std::size_t>(gIdx[k])]);
	}
	{
		constexpr std::size_t fLanes = simd::LaneCount<float>();
		std::array<int, fLanes> gIdx {};
		for (std::size_t k = 0; k < fLanes; ++k)
			gIdx[k] = static_cast<int>(k * 2);
		const auto pF = simd::Gather<float, fLanes>(zF.data(), gIdx.data());
		std::vector<float> dstF(20, 0.0F);
		simd::Scatter<float, fLanes>(dstF.data(), gIdx.data(), pF);
		for (std::size_t k = 0; k < fLanes; ++k)
			EXPECT_FLOAT_EQ(dstF[static_cast<std::size_t>(gIdx[k])], zF[static_cast<std::size_t>(gIdx[k])]);
	}
	{
		const int singleIdx = 5;
		const auto p1 = simd::Gather<double, 1>(zD.data(), &singleIdx);
		double dst1[8] {};
		simd::Scatter<double, 1>(dst1, &singleIdx, p1);
		EXPECT_DOUBLE_EQ(dst1[5], zD[5]);
	}

	// SparseVector empty & self-assignment lifecycle edge cases
	{
		constexpr auto P = la::Provider::OpenBlas;
		la::SparseVector<double, P> emptySv({}, 5);
		la::SparseVector<double, P> emptyCopy(emptySv);
		EXPECT_EQ(emptyCopy.NonZeroes(), 0u);
		EXPECT_EQ(emptyCopy.Size(), 5u);

		la::SparseVector<double, P> sv({ { 1, 2.0 }, { 3, 4.0 } }, 5);
		auto& svRef = sv;
		sv = svRef;
		sv = std::move(svRef);
		EXPECT_EQ(sv.NonZeroes(), 2u);

		// Npy++ serialization round-trip (non-empty and empty)
		const auto tmpPath = std::filesystem::temp_directory_path() / "la_test_sparse_vec.npz";
		sv.View().ToBinaryFile(tmpPath);
		la::SparseVector<double, P> loadedSv;
		loadedSv.FromBinaryFile(tmpPath);
		EXPECT_EQ(loadedSv.Size(), sv.Size());
		EXPECT_EQ(loadedSv.NonZeroes(), sv.NonZeroes());
		EXPECT_EQ(loadedSv.Get(), sv.Get());

		emptySv.ToBinaryFile(tmpPath);
		loadedSv.FromBinaryFile(tmpPath);
		EXPECT_EQ(loadedSv.Size(), 5u);
		EXPECT_EQ(loadedSv.NonZeroes(), 0u);
		std::filesystem::remove(tmpPath);
	}
}
