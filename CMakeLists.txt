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

	set(BLA_VENDOR OpenBLAS)
	find_package(BLAS REQUIRED)
	find_package(LAPACK REQUIRED)

elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "MKL")
	message("Selected MKL Linear Algebra Provider")

	set(MKL_INTERFACE lp64)
	find_package(MKL REQUIRED)
	target_compile_definitions(LinearAlgebra INTERFACE LA_USE_MKL)
	set(LA_DEPENDENCIES MKL::MKL)
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "OpenBlas")
	message("Selected OpenBLAS Linear Algebra Provider")

	set(BLA_VENDOR OpenBLAS)
	set(BLAS_DIR /usr/include/x86_64-linux-gnu)
	find_package(BLAS REQUIRED)
	find_package(LAPACK REQUIRED)
	target_compile_definitions(LinearAlgebra INTERFACE LA_USE_OPEN_BLAS)
	set(LA_DEPENDENCIES BLAS::BLAS LAPACK::LAPACK -llapacke)
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "cuBlas")
	message("Selected CUDA Linear Algebra Provider")
	target_compile_definitions(LinearAlgebra INTERFACE LA_USE_CUDA)
	set(LA_DEPENDENCIES cudaWrappers)
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "clBlas")
	message(FATAL_ERROR "not impl")
endif ()

if (LINEAR_ALGEBRA_PROVIDER STREQUAL "TEST" OR LINEAR_ALGEBRA_PROVIDER STREQUAL "cuBlas")
	add_subdirectory(Kernels)
endif ()

add_subdirectory(NpyCpp EXCLUDE_FROM_ALL)
target_link_libraries(LinearAlgebra INTERFACE ${LA_DEPENDENCIES} Npy++)
target_include_directories(LinearAlgebra INTERFACE .)

# only compile performance test if this is the current project
if (CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
	add_subdirectory(Profiler ${CMAKE_BINARY_DIR}/LinearAlgebra/Profiler EXCLUDE_FROM_ALL)
	add_subdirectory(Performance)
endif ()

if (CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
	add_subdirectory(UnitTests)
endif ()

