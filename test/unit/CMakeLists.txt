
if (CMAKE_BUILD_TYPE STREQUAL "Msan")
	create_test(
			NAME LinearAlgebraMsanSmoke
			SOURCES MsanSmoke.cpp
			DEPENDENCIES LinearAlgebraCore
	)
	return()
endif ()

find_package(Threads REQUIRED)
find_gtest()

if (LA_USE_MKL)
	# vector tests
	create_test(
			NAME MklVectorTests
			SOURCES MklVectorTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	# matrix tests
	create_test(
			NAME MklMatrixTests
			SOURCES MklMatrixTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	# sparse vector tests
	create_test(
			NAME MklSparseVectorTests
			SOURCES MklSparseVectorTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	# sparse matrix tests
	create_test(
			NAME MklSparseMatrixTests
			SOURCES MklSparseMatrixTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	# tridiagonal matrix tests
	create_test(
			NAME MklTridiagonalMatrixTests
			SOURCES MklTridiagonalMatrixTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	# cube tests
	create_test(
			NAME MklCubeTests
			SOURCES MklCubeTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME MklSparseCubeTests
			SOURCES MklSparseCubeTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME MklBackendTests
			SOURCES BackendTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME MklKernelTests
			SOURCES KernelTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME MklBackendRoutineTests
			SOURCES BackendRoutineTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME MklDriverTests
			SOURCES DriverTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)
endif ()

if (LA_USE_OPENBLAS)
	create_test(
			NAME OpenBlasVectorTests
			SOURCES OpenBlasVectorTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraOpenBlas
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME OpenBlasMatrixTests
			SOURCES OpenBlasMatrixTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraOpenBlas
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME OpenBlasSparseVectorTests
			SOURCES OpenBlasSparseVectorTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraOpenBlas
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME OpenBlasSparseMatrixTests
			SOURCES OpenBlasSparseMatrixTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraOpenBlas
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME OpenBlasSparseCubeTests
			SOURCES OpenBlasSparseCubeTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraOpenBlas
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME OpenBlasBackendTests
			SOURCES BackendTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraOpenBlas
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME OpenBlasKernelTests
			SOURCES KernelTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraOpenBlas
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME OpenBlasBackendRoutineTests
			SOURCES BackendRoutineTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraOpenBlas
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME OpenBlasDriverTests
			SOURCES DriverTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraOpenBlas
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)
endif ()

if (LA_USE_AOCL)
	create_test(
			NAME AoclBackendTests
			SOURCES BackendTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraAocl
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)
endif ()

if (LA_USE_EIGEN)
	create_test(
			NAME EigenBackendTests
			SOURCES BackendTests.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraEigen
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)
endif ()

if (NOT LA_USE_MKL AND NOT LA_USE_OPENBLAS AND NOT LA_USE_AOCL AND NOT LA_USE_EIGEN)
	create_test(
			NAME KernelTests
			SOURCES KernelTests.cpp
			DEPENDENCIES LinearAlgebraCore
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			NAME DriverTests
			SOURCES DriverTests.cpp
			DEPENDENCIES LinearAlgebraCore
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)
endif ()

if (LA_USE_CUDA)
	create_test(
			GPU
			NAME CudaVectorTests
			SOURCES CudaVectorTests.cpp
			DEPENDENCIES LinearAlgebraCore
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			GPU
			NAME CudaMatrixTests
			SOURCES CudaMatrixTests.cpp
			DEPENDENCIES LinearAlgebraCore
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			GPU
			NAME CudaSparseVectorTests
			SOURCES CudaSparseVectorTests.cpp
			DEPENDENCIES LinearAlgebraCore
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			GPU
			NAME CudaSparseMatrixTests
			SOURCES CudaSparseMatrixTests.cpp
			DEPENDENCIES LinearAlgebraCore
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			GPU
			NAME CudaTridiagonalMatrixTests
			SOURCES CudaTridiagonalMatrixTests.cpp
			DEPENDENCIES LinearAlgebraCore
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			GPU
			NAME CudaCubeTests
			SOURCES CudaCubeTests.cpp
			DEPENDENCIES LinearAlgebraCore
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			GPU
			NAME CudaSparseCubeTests
			SOURCES CudaSparseCubeTests.cpp
			DEPENDENCIES LinearAlgebraCore
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)

	create_test(
			GPU
			NAME CudaBackendTests
			SOURCES CudaBackendTests.cpp
			DEPENDENCIES LinearAlgebraCore
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)
endif ()
