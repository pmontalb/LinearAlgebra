
create_executable(
	NAME MklBlasProfiler
	SOURCES MklBlasProfiler.cpp
	DEPENDENCIES Profiler
	SYSTEM_DEPENDENCIES MKL::MKL
	PUBLIC_COMPILE_DEFINITIONS LA_USE_MKL
)

create_executable(
	NAME OpenBlasProfiler
	SOURCES OpenBlasProfiler.cpp
	DEPENDENCIES Profiler
	SYSTEM_DEPENDENCIES BLAS::BLAS LAPACK::LAPACK -llapacke
	PUBLIC_COMPILE_DEFINITIONS LA_USE_OPEN_BLAS
)

create_executable(
	NAME CublasProfiler
	SOURCES CublasProfiler.cpp
	DEPENDENCIES cudaWrappers Profiler
	PUBLIC_COMPILE_DEFINITIONS LA_USE_CUDA
)
