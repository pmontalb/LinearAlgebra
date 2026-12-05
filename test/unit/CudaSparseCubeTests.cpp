
#ifndef LA_USE_CUDA
	#error "wrong setup"
#endif

#include "SparseCubeTestTemplate.h"
#include "IgnoreWarning.h"

#include "Sparse/Solvers/QrSparseSolver.h"

using CudaType = std::integral_constant<int, static_cast<int>(la::MemoryDomain::Device)>;

#ifdef __clang__
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wused-but-marked-unused")
#endif

INSTANTIATE_TYPED_TEST_SUITE_P(Cuda, SparseCubeTests, CudaType, );

#ifdef __clang__
__STOP_IGNORING_WARNINGS__
#endif

