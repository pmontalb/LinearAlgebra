add_library(LinearAlgebraCore INTERFACE)
add_library(LinearAlgebra INTERFACE)

#### Backend configs ####
if (LA_USE_MKL)
    set(MKL_INTERFACE lp64)
    if (CMAKE_BUILD_TYPE STREQUAL "Tsan"
            OR (DETECTED_COMPILER_FLAVOR STREQUAL "AOCC" AND CMAKE_BUILD_TYPE MATCHES "^(Asan|AsanUbsan|Lsan)$"))
        # Under TSan, uninstrumented libiomp5.so OpenMP barriers cause false-positive data races.
        # Under AOCC + ASan/LSan, AOCC's libiomp5.so in RPATH shadows Intel's and leaks 224 bytes on exit.
        set(MKL_THREADING sequential)
    endif ()
    find_package(MKL CONFIG REQUIRED
            HINTS
            "$ENV{MKLROOT}/lib/cmake/mkl"
            "$ENV{ONEAPI_ROOT}/mkl/latest/lib/cmake/mkl"
            PATHS
            "/opt/intel/oneapi/mkl/latest/lib/cmake/mkl"
            "C:/Program Files (x86)/Intel/oneAPI/mkl/latest/lib/cmake/mkl"
    )

    add_library(LinearAlgebraMkl INTERFACE)
    if (MKL_INCLUDE)
        target_include_directories(LinearAlgebraMkl SYSTEM INTERFACE ${MKL_INCLUDE})
    endif ()
    if (UNIX AND NOT APPLE)
        target_link_options(LinearAlgebraMkl INTERFACE "LINKER:--no-as-needed")
    endif ()
    target_link_libraries(LinearAlgebraMkl INTERFACE MKL::MKL)
    target_compile_definitions(LinearAlgebraMkl INTERFACE LA_USE_MKL)
endif ()

if (LA_USE_AOCL)
    set(AOCL_ROOT "$ENV{AOCL_ROOT}" CACHE PATH "Path to external AOCL installation")
    add_library(LinearAlgebraAocl INTERFACE)
    if (AOCL_ROOT AND EXISTS "${AOCL_ROOT}/amd-blis/include/LP64" AND EXISTS "${AOCL_ROOT}/amd-libflame/include/LP64")
        target_include_directories(LinearAlgebraAocl SYSTEM INTERFACE
                "${AOCL_ROOT}/amd-blis/include/LP64"
                "${AOCL_ROOT}/amd-libflame/include/LP64"
        )
        target_link_directories(LinearAlgebraAocl INTERFACE
                "${AOCL_ROOT}/amd-libflame/lib/LP64"
                "${AOCL_ROOT}/amd-blis/lib/LP64"
                "${AOCL_ROOT}/amd-utils/lib"
        )
        target_link_libraries(LinearAlgebraAocl INTERFACE flame blis-mt m pthread)
    else ()
        find_package(AOCL REQUIRED)
        target_link_libraries(LinearAlgebraAocl INTERFACE AOCL::AOCL)
    endif ()
    target_compile_definitions(LinearAlgebraAocl INTERFACE LA_USE_AOCL)
endif ()

if (LA_USE_OPENBLAS)
    find_package(OpenBLAS QUIET)
    if (NOT OpenBLAS_FOUND)
        set(BLA_VENDOR OpenBLAS)
        find_package(BLAS REQUIRED)
        find_package(LAPACK REQUIRED)
        set(OpenBLAS_INCLUDE_DIRS "")
    elseif (NOT BLAS_LIBRARIES)
        set(BLAS_LIBRARIES ${OpenBLAS_LIBRARY})
    endif ()

    add_library(LinearAlgebraOpenBlas INTERFACE)
    if (OpenBLAS_INCLUDE_DIRS AND EXISTS "${OpenBLAS_INCLUDE_DIRS}")
        target_include_directories(LinearAlgebraOpenBlas INTERFACE ${OpenBLAS_INCLUDE_DIRS})
    endif ()
    target_link_libraries(LinearAlgebraOpenBlas INTERFACE openblas lapacke)
    target_compile_definitions(LinearAlgebraOpenBlas INTERFACE LA_USE_OPENBLAS LA_USE_OPEN_BLAS)
endif ()

if (LA_USE_EIGEN)
    set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../submodules/Eigen ${CMAKE_CURRENT_BINARY_DIR}/Eigen EXCLUDE_FROM_ALL)
    get_target_property(_eigen_real Eigen3::Eigen ALIASED_TARGET)
    if (NOT _eigen_real)
        set(_eigen_real Eigen3::Eigen)
    endif ()
    get_target_property(_eigen_inc ${_eigen_real} INTERFACE_INCLUDE_DIRECTORIES)
    if (_eigen_inc)
        set_target_properties(${_eigen_real} PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_eigen_inc}")
    endif ()

    add_library(LinearAlgebraEigen INTERFACE)
    target_link_libraries(LinearAlgebraEigen INTERFACE Eigen3::Eigen)
    target_compile_definitions(LinearAlgebraEigen INTERFACE LA_USE_EIGEN)
endif ()

target_link_libraries(LinearAlgebraCore INTERFACE Npy++ Simd)
target_include_directories(LinearAlgebraCore INTERFACE .)

if (LA_USE_CUDA)
    message(STATUS "Using CUDA for GPU LA kernels")
    target_compile_definitions(LinearAlgebraCore INTERFACE LA_USE_CUDA)
    add_subdirectory(Routines/Device)
    target_link_libraries(LinearAlgebraCore INTERFACE cudaWrappers)
endif ()

target_link_libraries(LinearAlgebra INTERFACE LinearAlgebraCore)

if (LA_USE_MKL)
    message(STATUS "Using MKL for LA kernels")
    target_link_libraries(LinearAlgebra INTERFACE LinearAlgebraMkl)
elseif (LA_USE_AOCL)
    message(STATUS "Using AOCL for LA kernels")
    target_link_libraries(LinearAlgebra INTERFACE LinearAlgebraAocl)
elseif (LA_USE_OPENBLAS)
    message(STATUS "Using OpenBLAS for LA kernels")
    target_link_libraries(LinearAlgebra INTERFACE LinearAlgebraOpenBlas)
elseif (LA_USE_EIGEN)
    message(STATUS "Using Eigen for LA kernels")
    target_link_libraries(LinearAlgebra INTERFACE LinearAlgebraEigen)
else ()
    message(STATUS "Using header-only host LA kernels")
endif ()
##########################

la_configure_dispatch_option(LA_DENSE_L1_DISPATCH L1 "Dense BLAS Level 1 dispatch")
la_configure_dispatch_option(LA_DENSE_L2_DISPATCH L2 "Dense BLAS Level 2 dispatch")
la_configure_dispatch_option(LA_DENSE_L3_DISPATCH L3 "Dense BLAS Level 3 dispatch")
la_configure_dispatch_option(LA_DENSE_SOLVERS_DISPATCH SOLVERS "Dense LAPACK / solvers dispatch")
la_configure_dispatch_option(LA_SPARSE_L1_DISPATCH SPARSE_L1 "Sparse BLAS Level 1 dispatch")
la_configure_dispatch_option(LA_SPARSE_L2_DISPATCH SPARSE_L2 "Sparse BLAS Level 2 dispatch")
la_configure_dispatch_option(LA_SPARSE_L3_DISPATCH SPARSE_L3 "Sparse BLAS Level 3 dispatch")
la_configure_dispatch_option(LA_SPARSE_SOLVERS_DISPATCH SPARSE_SOLVERS "Sparse solvers dispatch")
