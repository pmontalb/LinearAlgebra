
#ifndef LA_USE_OPEN_BLAS
	#error "wrong setup"
#endif

#include "VectorTestTemplate.h"

using OpenBlasType = std::integral_constant<int, static_cast<int>(la::MemoryDomain::Host)>;

#ifdef __clang__
	#include "IgnoreWarning.h"
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wused-but-marked-unused")
#endif

INSTANTIATE_TYPED_TEST_SUITE_P(OpenBlas, VectorTests, OpenBlasType, );

#ifdef __clang__
__STOP_IGNORING_WARNINGS__
#endif
