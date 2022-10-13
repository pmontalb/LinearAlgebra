
#ifndef LA_USE_LAPACK_BLAS
	#error "wrong setup"
#endif

#include "MatrixTestTemplate.h"
#include "IgnoreWarning.h"

using BlasLapackType = std::integral_constant<int, static_cast<int>(la::Provider::BlasLapack)>;

#ifdef __clang__
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wused-but-marked-unused")
#endif

INSTANTIATE_TYPED_TEST_SUITE_P(BlasLapack, MatrixTests, BlasLapackType, );

#ifdef __clang__
__STOP_IGNORING_WARNINGS__
#endif
