
function(la_add_microbenchmark TARGET_NAME)
	if (LA_USE_CUDA)
		create_executable(
				NAME ${TARGET_NAME}
				SOURCES KernelMicrobenchmarks.cpp
				DEPENDENCIES ${ARGN} Profiler
				SYSTEM_DEPENDENCIES CUDA::cudart CUDA::cublas CUDA::cusolver
		)
	else ()
		create_executable(
				NAME ${TARGET_NAME}
				SOURCES KernelMicrobenchmarks.cpp
				DEPENDENCIES ${ARGN} Profiler
		)
	endif ()
endfunction()

if (LA_USE_MKL)
	create_executable(
			NAME MklBlasProfiler
			SOURCES MklBlasProfiler.cpp
			DEPENDENCIES LinearAlgebraCore LinearAlgebraMkl Profiler
	)
endif ()

if (LA_USE_CUDA)
	create_executable(
			NAME CublasProfiler
			SOURCES CublasProfiler.cpp
			DEPENDENCIES cudaWrappers LinearAlgebra Profiler
			PUBLIC_COMPILE_DEFINITIONS LA_USE_CUDA
	)
endif ()

la_add_microbenchmark(KernelMicrobenchmarks LinearAlgebra)

if (LA_USE_MKL)
	la_add_microbenchmark(KernelMicrobenchmarksMkl LinearAlgebraCore LinearAlgebraMkl)
endif ()
if (LA_USE_AOCL)
	la_add_microbenchmark(KernelMicrobenchmarksAocl LinearAlgebraCore LinearAlgebraAocl)
endif ()
if (LA_USE_OPENBLAS)
	la_add_microbenchmark(KernelMicrobenchmarksOpenBlas LinearAlgebraCore LinearAlgebraOpenBlas)
endif ()
if (LA_USE_EIGEN)
	la_add_microbenchmark(KernelMicrobenchmarksEigen LinearAlgebraCore LinearAlgebraEigen)
endif ()
