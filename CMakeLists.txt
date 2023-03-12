include_guard()

cmake_minimum_required(VERSION 3.14)
project(LinearAlgebra)

set(LINEAR_ALGEBRA_PROVIDER "TEST" CACHE STRING "Linear algebra provider")
set_property(CACHE LINEAR_ALGEBRA_PROVIDER PROPERTY STRINGS MKL OpenBlas cuBlas TEST)

if (LINEAR_ALGEBRA_PROVIDER STREQUAL "TEST" OR LINEAR_ALGEBRA_PROVIDER STREQUAL "cuBlas")
	set(LANGUAGES_USE_CUDA ON)
endif ()

include(${CMAKE_SOURCE_DIR}/cmake/All.cmake)

add_library(LinearAlgebra INTERFACE)

if (LINEAR_ALGEBRA_PROVIDER STREQUAL "TEST")
	set(MKL_INTERFACE lp64)
	find_package(MKL REQUIRED)
	set(LA_DEPENDENCIES MKL::MKL)

	#	set(BLA_VENDOR Generic)
	#	set(BLAS_DIR /usr/include/x86_64-linux-gnu/blas)
	#	set(BLAS_LIBDIR /usr/lib/x86_64-linux-gnu/blas)
	#	find_package(BLAS REQUIRED)
	#	find_package(LAPACK REQUIRED)
	#	set(BLAS_LAPACK_INCLUDES ${BLAS_INCLUDE_DIR} ${LAPACK_INCLUDE_DIR})
	#	set(BLAS_LAPACK_LIBRARIES ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
	#	set(BLAS_LIBRARIES "")
	#	set(LAPACK_LIBRARIES "")

	set(BLA_VENDOR OpenBLAS)
	find_package(BLAS REQUIRED)
	find_package(LAPACK REQUIRED)

	#	set(BLA_VENDOR ATLAS)
	#	set(BLAS_DIR /usr/include/x86_64-linux-gnu/atlas)
	#	set(BLAS_LIBDIR /usr/lib/x86_64-linux-gnu/atlas)
	#	find_package(BLAS REQUIRED)
	#	set(LAPACK_DIR /usr/include/x86_64-linux-gnu/atlas)
	#	set(LAPACK_LIBDIR /usr/lib/x86_64-linux-gnu/atlas)
	#	find_package(LAPACK REQUIRED)
	#	set(ATLAS_INCLUDES ${BLAS_INCLUDE_DIR} ${LAPACK_INCLUDE_DIR})
	#	set(ATLAS_LIBRARIES ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "MKL")
	message("Selected MKL Linear Algebra Provider")

	find_package(MKL REQUIRED)
	target_compile_definitions(LinearAlgebra PUBLIC LA_USE_MKL)
	set(LA_DEPENDENCIES MKL::MKL)
	#elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "Blas")
	#	message("Selected Generic Blas Linear Algebra Provider")
	#
	#	find_package(BLAS REQUIRED)
	#	find_package(LAPACK REQUIRED)
	#	target_compile_definitions(LinearAlgebra PUBLIC LA_USE_LAPACK_BLAS)
	#	set(LA_DEPENDENCIES BLAS::BLAS LAPACK::LAPACK)
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "OpenBlas")
	message("Selected OpenBLAS Linear Algebra Provider")

	set(BLA_VENDOR OpenBLAS)
	set(BLAS_DIR /usr/include/x86_64-linux-gnu)
	find_package(BLAS REQUIRED)
	find_package(LAPACK REQUIRED)
	target_compile_definitions(LinearAlgebra PUBLIC LA_USE_OPEN_BLAS)
	set(LA_DEPENDENCIES BLAS::BLAS LAPACK::LAPACK -llapacke)
	#elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "ATLAS")
	#	message("Selected ATLAS Linear Algebra Provider")
	#
	#	set(BLA_VENDOR ATLAS)
	#	set(BLAS_DIR /usr/include/x86_64-linux-gnu/atlas)
	#	find_package(BLAS REQUIRED)
	#	find_package(LAPACK REQUIRED)
	#	target_compile_definitions(LinearAlgebra PUBLIC LA_USE_ATLAS)
	#	set(LA_DEPENDENCIES BLAS::BLAS LAPACK::LAPACK)
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "cuBlas")
	message("Selected CUDA Linear Algebra Provider")
	target_compile_definitions(LinearAlgebra PUBLIC LA_USE_CUDA)
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "clBlas")
	message(FATAL_ERROR "not impl")
endif ()

if (LINEAR_ALGEBRA_PROVIDER STREQUAL "TEST" OR LINEAR_ALGEBRA_PROVIDER STREQUAL "cuBlas")
	add_subdirectory(Kernels)
endif ()

add_subdirectory(NpyCpp EXCLUDE_FROM_ALL)
target_link_libraries(LinearAlgebra INTERFACE ${LA_DEPENDENCIES} Npy++)

# only compile performance test if this is the current project
if (CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
	add_subdirectory(Profiler ${CMAKE_BINARY_DIR}/LinearAlgebra/Profiler EXCLUDE_FROM_ALL)
	add_subdirectory(Performance)
endif ()

if (CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
	add_subdirectory(UnitTests)
endif ()

create_executable(
		NAME debug
		SOURCES Debug.cpp
		DEPENDENCIES cudaWrappers LinearAlgebra
		SYSTEM_DEPENDENCIES MKL::MKL
		PUBLIC_COMPILE_DEFINITIONS LA_USE_CUDA LA_USE_MKL
)

