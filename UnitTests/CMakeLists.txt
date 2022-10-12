
include(FetchContent)
FetchContent_Declare(
		googletest
		GIT_REPOSITORY https://github.com/google/googletest.git
		GIT_TAG release-1.12.1
)
FetchContent_MakeAvailable(googletest)

create_test(
	NAME MklVectorTests
	SOURCES MklVectorTests.cpp
	SYSTEM_DEPENDENCIES
		MKL::MKL GTest::gtest_main
)
target_compile_definitions(MklVectorTests PRIVATE LA_USE_MKL)

create_test(
		NAME BlasLapackVectorTests
		SOURCES BlasLapackVectorTests.cpp
		PUBLIC_SYSTEM_INCLUDE_DIRECTORIES
			${BLAS_LAPACK_INCLUDES}
		SYSTEM_DEPENDENCIES
			${BLAS_LAPACK_LIBRARIES} GTest::gtest_main
)
target_compile_definitions(BlasLapackVectorTests PRIVATE LA_USE_LAPACK_BLAS)

create_test(
	NAME OpenBlasVectorTests
	SOURCES OpenBlasVectorTests.cpp
		PUBLIC_SYSTEM_INCLUDE_DIRECTORIES
		${OPEN_BLAS_INCLUDES}
	SYSTEM_DEPENDENCIES
		${OPEN_BLAS_LIBRARIES} GTest::gtest_main
)
target_compile_definitions(OpenBlasVectorTests PRIVATE LA_USE_OPEN_BLAS)

create_test(
	NAME AtlasVectorTests
	SOURCES AtlasVectorTests.cpp
	PUBLIC_SYSTEM_INCLUDE_DIRECTORIES
		${ATLAS_INCLUDES}
	SYSTEM_DEPENDENCIES
		${ATLAS_LIBRARIES} GTest::gtest_main
)
target_compile_definitions(AtlasVectorTests PRIVATE LA_USE_ATLAS)
