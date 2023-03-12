
include(FetchContent)
fetchcontent_declare(
		googletest
		GIT_REPOSITORY https://github.com/google/googletest.git
		GIT_TAG release-1.12.1
)
fetchcontent_makeavailable(googletest)

# vector tests
create_test(
		NAME MklVectorTests
		SOURCES MklVectorTests.cpp
		DEPENDENCIES LinearAlgebra
		SYSTEM_DEPENDENCIES MKL::MKL GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_MKL
)

create_test(
		NAME OpenBlasVectorTests
		SOURCES OpenBlasVectorTests.cpp
		DEPENDENCIES LinearAlgebra
		SYSTEM_DEPENDENCIES BLAS::BLAS LAPACK::LAPACK -llapacke GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_OPEN_BLAS
)

create_test(
		NAME CudaVectorTests
		SOURCES CudaVectorTests.cpp
		DEPENDENCIES cudaWrappers LinearAlgebra
		SYSTEM_DEPENDENCIES GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_CUDA
)

# matrix tests
create_test(
		NAME MklMatrixTests
		SOURCES MklMatrixTests.cpp
		DEPENDENCIES LinearAlgebra
		SYSTEM_DEPENDENCIES MKL::MKL GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_MKL
)

create_test(
		NAME OpenBlasMatrixTests
		SOURCES OpenBlasMatrixTests.cpp
		DEPENDENCIES LinearAlgebra
		SYSTEM_DEPENDENCIES BLAS::BLAS LAPACK::LAPACK -llapacke GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_OPEN_BLAS
)

create_test(
		NAME CudaMatrixTests
		SOURCES CudaMatrixTests.cpp
		DEPENDENCIES cudaWrappers LinearAlgebra
		SYSTEM_DEPENDENCIES GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_CUDA
)

# sparse vector tests
create_test(
		NAME MklSparseVectorTests
		SOURCES MklSparseVectorTests.cpp
		DEPENDENCIES LinearAlgebra
		SYSTEM_DEPENDENCIES MKL::MKL GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_MKL
)

create_test(
		NAME CudaSparseVectorTests
		SOURCES CudaSparseVectorTests.cpp
		DEPENDENCIES cudaWrappers LinearAlgebra
		SYSTEM_DEPENDENCIES GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_CUDA
)

# sparse matrix tests
create_test(
		NAME MklSparseMatrixTests
		SOURCES MklSparseMatrixTests.cpp
		DEPENDENCIES LinearAlgebra
		SYSTEM_DEPENDENCIES MKL::MKL GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_MKL
)

create_test(
		NAME CudaSparseMatrixTests
		SOURCES CudaSparseMatrixTests.cpp
		DEPENDENCIES cudaWrappers LinearAlgebra
		SYSTEM_DEPENDENCIES GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_CUDA
)

# tridiagonal vector tests
create_test(
		NAME MklTridiagonalMatrixTests
		SOURCES MklTridiagonalMatrixTests.cpp
		DEPENDENCIES LinearAlgebra
		SYSTEM_DEPENDENCIES MKL::MKL GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_MKL
)

create_test(
		NAME CudaTridiagonalMatrixTests
		SOURCES CudaTridiagonalMatrixTests.cpp
		DEPENDENCIES cudaWrappers LinearAlgebra
		SYSTEM_DEPENDENCIES GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_CUDA
)

# cube tests
create_test(
		NAME MklCubeTests
		SOURCES MklCubeTests.cpp
		DEPENDENCIES LinearAlgebra
		SYSTEM_DEPENDENCIES MKL::MKL GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_MKL
)
create_test(
		NAME CudaCubeTests
		SOURCES CudaCubeTests.cpp
		DEPENDENCIES cudaWrappers LinearAlgebra
		SYSTEM_DEPENDENCIES GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_CUDA
)

create_test(
		NAME MklSparseCubeTests
		SOURCES MklSparseCubeTests.cpp
		DEPENDENCIES LinearAlgebra
		SYSTEM_DEPENDENCIES MKL::MKL GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_MKL
)
create_test(
		NAME CudaSparseCubeTests
		SOURCES CudaSparseCubeTests.cpp
		DEPENDENCIES cudaWrappers LinearAlgebra
		SYSTEM_DEPENDENCIES GTest::gtest_main
		PUBLIC_COMPILE_DEFINITIONS LA_USE_CUDA
)
