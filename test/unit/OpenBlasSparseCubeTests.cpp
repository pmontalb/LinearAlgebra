
#ifndef LA_USE_OPEN_BLAS
	#error "wrong setup"
#endif

#include "SparseCubeTestTemplate.h"
#include "IgnoreWarning.h"

using OpenBlasType = std::integral_constant<int, static_cast<int>(la::Provider::OpenBlas)>;

#ifdef __clang__
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wused-but-marked-unused")
#endif

INSTANTIATE_TYPED_TEST_SUITE_P(OpenBlas, SparseCubeTests, OpenBlasType, );

#ifdef __clang__
__STOP_IGNORING_WARNINGS__
#endif

TEST(HostSparseTensorTests, ViewAndSliceZeroCopy)
{
	constexpr auto P = la::Provider::OpenBlas;
	using Triple = la::SparseKeyValueTriple<double>;

	const std::vector<std::vector<Triple>> triples {
		{ { 0, 0, 2.0 }, { 1, 1, 3.0 }, { 2, 2, 4.0 } },
		{ { 0, 0, 5.0 }, { 1, 1, 6.0 }, { 2, 2, 7.0 } }
	};

	la::SparseTensor<double, P> tensor(triples, 3, 3);
	const la::SparseTensorView<const double, P> cview = tensor;
	EXPECT_EQ(cview.Rows(), 3u);
	EXPECT_EQ(cview.Cols(), 3u);
	EXPECT_EQ(cview.Slices(), 2u);
	EXPECT_EQ(cview.ThirdPartyHandle(), 0u);

	const auto slice0 = cview.Slice(0);
	const auto slice1 = cview.Slice(1);
	EXPECT_EQ(slice0.ThirdPartyHandle(), 0u);
	EXPECT_DOUBLE_EQ(slice0.AsDense()(0, 0), 2.0);
	EXPECT_DOUBLE_EQ(slice1.AsDense()(2, 2), 7.0);

	// View batched dot matches owning tensor batched dot
	const auto x = la::LinSpace<double, P>(1.0, 3.0, 3);
	const auto yOwned = tensor.BatchedDot(x);
	const auto yView = cview.BatchedDot(x);
	for (std::size_t j = 0; j < 2; ++j)
		for (std::size_t i = 0; i < 3; ++i)
			EXPECT_NEAR(yView(i, j), yOwned(i, j), 1e-12);

	// Empty SparseTensor copy & copy/move assignment (self and non-self)
	la::SparseTensor<double, P> emptyTensor;
	const la::SparseTensor<double, P> emptyCopy(emptyTensor);
	EXPECT_TRUE(emptyCopy.Empty());
	auto& tRef = tensor;
	tensor = tRef;
	tensor = std::move(tRef);
	la::SparseTensor<double, P> assignedTensor;
	assignedTensor = tensor;
	la::SparseTensor<double, P> movedTensor;
	movedTensor = std::move(assignedTensor);
	EXPECT_EQ(movedTensor.Slices(), 2u);

	// Npy++ serialization round-trip (non-empty and empty)
	const auto tmpPath = std::filesystem::temp_directory_path() / "la_test_sparse_tensor.npz";
	movedTensor.View().ToBinaryFile(tmpPath);
	la::SparseTensor<double, P> loadedTensor;
	loadedTensor.FromBinaryFile(tmpPath);
	EXPECT_EQ(loadedTensor.Rows(), movedTensor.Rows());
	EXPECT_EQ(loadedTensor.Cols(), movedTensor.Cols());
	EXPECT_EQ(loadedTensor.Slices(), movedTensor.Slices());
	EXPECT_EQ(loadedTensor.Slice(0).Get(), movedTensor.Slice(0).Get());
	EXPECT_EQ(loadedTensor.Slice(1).Get(), movedTensor.Slice(1).Get());

	emptyTensor.ToBinaryFile(tmpPath);
	loadedTensor.FromBinaryFile(tmpPath);
	EXPECT_TRUE(loadedTensor.Empty());
	std::filesystem::remove(tmpPath);
}
