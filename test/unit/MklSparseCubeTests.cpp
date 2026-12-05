
#ifndef LA_USE_MKL
	#error "wrong setup"
#endif

#include "SparseCubeTestTemplate.h"
#include "IgnoreWarning.h"

#include "Sparse/Solvers/PardisoLuSparseSolver.h"

using MklType = std::integral_constant<int, static_cast<int>(la::MemoryDomain::Host)>;

#ifdef __clang__
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wused-but-marked-unused")
#endif

INSTANTIATE_TYPED_TEST_SUITE_P(Mkl, SparseCubeTests, MklType, );

#ifdef __clang__
__STOP_IGNORING_WARNINGS__
#endif
