include_guard()

cmake_minimum_required(VERSION 3.16)
project(LinearAlgebra)

option(LA_USE_OPENBLAS "Use OpenBLAS as CPU LinearAlgebra backend" OFF)
option(LA_USE_MKL "Use Intel oneAPI MKL as CPU LinearAlgebra backend" ON)
option(LA_USE_AOCL "Use AMD AOCL as CPU LinearAlgebra backend" OFF)
option(LA_USE_EIGEN "Use Eigen as CPU LinearAlgebra backend" OFF)
option(LA_USE_CUDA "Enable CUDA / cuBLAS / cuSPARSE / cuSOLVER backend" ON)

function(la_configure_dispatch_option OPTION_NAME MACRO_SUFFIX DESCRIPTION)
	set(${OPTION_NAME} "AUTO" CACHE STRING "${DESCRIPTION} (AUTO, KERNEL, BACKEND)")
	set_property(CACHE ${OPTION_NAME} PROPERTY STRINGS AUTO KERNEL BACKEND)
	string(TOUPPER "${${OPTION_NAME}}" _dispatch_mode)
	if (_dispatch_mode STREQUAL "KERNEL")
		target_compile_definitions(LinearAlgebraCore INTERFACE LA_FORCE_KERNEL_${MACRO_SUFFIX})
		message(STATUS "LA dispatch ${OPTION_NAME}: KERNEL (LA_FORCE_KERNEL_${MACRO_SUFFIX})")
	elseif (_dispatch_mode STREQUAL "BACKEND")
		target_compile_definitions(LinearAlgebraCore INTERFACE LA_FORCE_BACKEND_${MACRO_SUFFIX})
		message(STATUS "LA dispatch ${OPTION_NAME}: BACKEND (LA_FORCE_BACKEND_${MACRO_SUFFIX})")
	elseif (NOT _dispatch_mode STREQUAL "AUTO")
		message(FATAL_ERROR "Invalid ${OPTION_NAME}='${${OPTION_NAME}}'. Expected one of: AUTO, KERNEL, BACKEND")
	endif ()
endfunction()

if (LA_USE_CUDA)
	set(LANGUAGES_USE_CUDA ON)
endif ()

include(${CMAKE_SOURCE_DIR}/cmake/All.cmake)

add_subdirectory(submodules/NpyCpp EXCLUDE_FROM_ALL)
add_subdirectory(submodules/Simd EXCLUDE_FROM_ALL)

add_subdirectory(LinearAlgebra)

if (PROJECT_IS_TOP_LEVEL)
	add_subdirectory(submodules/Profiler ${CMAKE_BINARY_DIR}/LinearAlgebra/Profiler EXCLUDE_FROM_ALL)
	add_subdirectory(test/performance)
	if (CMAKE_TESTING_ENABLED)
		add_subdirectory(test/unit)
	endif ()
endif ()
