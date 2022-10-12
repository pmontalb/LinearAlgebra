include_guard()

cmake_minimum_required(VERSION 3.14)
project(NpyCpp)

include(${CMAKE_SOURCE_DIR}/cmake/All.cmake)

set(LINEAR_ALGEBRA_PROVIDER "TEST" CACHE STRING "Linear algebra provider")
set_property(CACHE LINEAR_ALGEBRA_PROVIDER PROPERTY STRINGS MKL OpenBlas ATLAS Blas cuBlas clBlas TEST)

if (LINEAR_ALGEBRA_PROVIDER STREQUAL "TEST")
	find_package(MKL REQUIRED)
	set(LA_DEPENDENCIES MKL::MKL)

	set(BLA_VENDOR Generic)
	set(BLAS_DIR /usr/include/x86_64-linux-gnu/blas)
	find_package(BLAS REQUIRED)
	find_package(LAPACK REQUIRED)
	set(BLAS_LAPACK_INCLUDES ${BLAS_INCLUDE_DIR} ${LAPACK_INCLUDE_DIR})
	set(BLAS_LAPACK_LIBRARIES ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})

	set(BLA_VENDOR OpenBLAS)
	set(BLAS_DIR /usr/include/x86_64-linux-gnu)
	find_package(BLAS REQUIRED)
	set(OPEN_BLAS_INCLUDES ${BLAS_INCLUDE_DIR})
	set(OPEN_BLAS_LIBRARIES ${BLAS_LIBRARIES})

	set(BLA_VENDOR ATLAS)
	set(BLAS_DIR /usr/include/x86_64-linux-gnu/atlas)
	find_package(BLAS REQUIRED)
	set(ATLAS_INCLUDES ${BLAS_INCLUDE_DIR})
	set(ATLAS_LIBRARIES ${BLAS_LIBRARIES})
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "MKL")
	message("Selected MKL Linear Algebra Provider")

	find_package(MKL REQUIRED)
	add_compile_definitions(LA_USE_MKL)
	set(LA_DEPENDENCIES MKL::MKL)
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "Blas")
	message("Selected Generic Blas Linear Algebra Provider")

	find_package(BLAS REQUIRED)
	find_package(LAPACK REQUIRED)
	add_compile_definitions(LA_USE_LAPACK_BLAS)
	set(LA_DEPENDENCIES BLAS::BLAS LAPACK::LAPACK)
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "OpenBlas")
	message("Selected OpenBLAS Linear Algebra Provider")

	set(BLA_VENDOR OpenBLAS)
	set(BLAS_DIR /usr/include/x86_64-linux-gnu)
	find_package(BLAS REQUIRED)
	add_compile_definitions(LA_USE_OPEN_BLAS)
	set(LA_DEPENDENCIES BLAS::BLAS)
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "ATLAS")
	message("Selected ATLAS Linear Algebra Provider")

	set(BLA_VENDOR ATLAS)
	set(BLAS_DIR /usr/include/x86_64-linux-gnu/atlas)
	find_package(BLAS REQUIRED)
	add_compile_definitions(LA_USE_ATLAS)
	set(LA_DEPENDENCIES BLAS::BLAS)
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "cuBlas")
	message(FATAL_ERROR "not impl")
elseif (LINEAR_ALGEBRA_PROVIDER STREQUAL "clBlas")
	message(FATAL_ERROR "not impl")
endif()

create_executable(
	NAME Main
	SOURCES main.cpp
	SYSTEM_DEPENDENCIES
#		MKL::MKL
#		OpenBlas::OpenBlas
		${LA_DEPENDENCIES}
)

add_subdirectory(UnitTests)


