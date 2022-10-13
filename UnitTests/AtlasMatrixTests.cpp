
#ifndef LA_USE_ATLAS
	#error "wrong setup"
#endif

#include "MatrixTestTemplate.h"
#include "IgnoreWarning.h"

using AtlasType = std::integral_constant<int, static_cast<int>(la::Provider::Atlas)>;

#ifdef __clang__
__START_IGNORING_WARNINGS__
__IGNORE_WARNING__("-Wused-but-marked-unused")
#endif

INSTANTIATE_TYPED_TEST_SUITE_P(Atlas, MatrixTests, AtlasType, );

#ifdef __clang__
__STOP_IGNORING_WARNINGS__
#endif
