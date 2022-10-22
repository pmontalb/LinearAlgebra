
include(FetchContent)
FetchContent_Declare(
		googletest
		GIT_REPOSITORY https://github.com/google/googletest.git
		GIT_TAG release-1.12.1
)
FetchContent_MakeAvailable(googletest)

# vector tests
create_test(
	NAME MklVectorTests
	SOURCES MklVectorTests.cpp
	SYSTEM_DEPENDENCIES
		MKL::MKL GTest::gtest_main
)
target_compile_definitions(MklVectorTests PRIVATE LA_USE_MKL)

#create_test(
#		NAME BlasLapackVectorTests
#		SOURCES BlasLapackVectorTests.cpp
#		PUBLIC_SYSTEM_INCLUDE_DIRECTORIES
#			${BLAS_LAPACK_INCLUDES}
#		SYSTEM_DEPENDENCIES
#			${BLAS_LAPACK_LIBRARIES} GTest::gtest_main
#)
#target_compile_definitions(BlasLapackVectorTests PRIVATE LA_USE_LAPACK_BLAS)

create_test(
	NAME OpenBlasVectorTests
	SOURCES OpenBlasVectorTests.cpp
	SYSTEM_DEPENDENCIES
		BLAS::BLAS LAPACK::LAPACK -llapacke GTest::gtest_main
)
target_compile_definitions(OpenBlasVectorTests PRIVATE LA_USE_OPEN_BLAS)

#create_test(
#	NAME AtlasVectorTests
#	SOURCES AtlasVectorTests.cpp
#	PUBLIC_SYSTEM_INCLUDE_DIRECTORIES
#		${ATLAS_INCLUDES}
#	SYSTEM_DEPENDENCIES
#		${ATLAS_LIBRARIES} GTest::gtest_main
#)
#target_compile_definitions(AtlasVectorTests PRIVATE LA_USE_ATLAS)

create_test(
	NAME CudaVectorTests
	SOURCES CudaVectorTests.cpp
	DEPENDENCIES
		cudaWrappers
	SYSTEM_DEPENDENCIES
		GTest::gtest_main
)
target_compile_definitions(CudaVectorTests PRIVATE LA_USE_CUDA)

# matrix tests
create_test(
	NAME MklMatrixTests
	SOURCES MklMatrixTests.cpp
	SYSTEM_DEPENDENCIES
	MKL::MKL GTest::gtest_main
)
target_compile_definitions(MklMatrixTests PRIVATE LA_USE_MKL)

#create_test(
#	NAME BlasLapackMatrixTests
#	SOURCES BlasLapackMatrixTests.cpp
#	PUBLIC_SYSTEM_INCLUDE_DIRECTORIES
#		${BLAS_LAPACK_INCLUDES}
#	SYSTEM_DEPENDENCIES
#		${BLAS_LAPACK_LIBRARIES} GTest::gtest_main
#)
#target_compile_definitions(BlasLapackMatrixTests PRIVATE LA_USE_LAPACK_BLAS)

create_test(
	NAME OpenBlasMatrixTests
	SOURCES OpenBlasMatrixTests.cpp
	SYSTEM_DEPENDENCIES
		BLAS::BLAS LAPACK::LAPACK -llapacke GTest::gtest_main
)
target_compile_definitions(OpenBlasMatrixTests PRIVATE LA_USE_OPEN_BLAS)

create_test(
		NAME CudaMatrixTests
		SOURCES CudaMatrixTests.cpp
		DEPENDENCIES
			cudaWrappers
		SYSTEM_DEPENDENCIES
			GTest::gtest_main
)
target_compile_definitions(MklMatrixTests PRIVATE LA_USE_MKL)

#create_test(
#	NAME AtlasMatrixTests
#	SOURCES AtlasMatrixTests.cpp
#	PUBLIC_SYSTEM_INCLUDE_DIRECTORIES
#		${ATLAS_INCLUDES}
#	SYSTEM_DEPENDENCIES
#		${ATLAS_LIBRARIES} GTest::gtest_main
#)
#target_compile_definitions(AtlasMatrixTests PRIVATE LA_USE_ATLAS)
