
create_executable(
		NAME MklBlasProfiler
		SOURCES MklBlasProfiler.cpp
		DEPENDENCIES LinearAlgebra Profiler
		SYSTEM_DEPENDENCIES MKL::MKL
		PUBLIC_COMPILE_DEFINITIONS LA_USE_MKL
)

create_executable(
		NAME CublasProfiler
		SOURCES CublasProfiler.cpp
		DEPENDENCIES cudaWrappers LinearAlgebra Profiler
		PUBLIC_COMPILE_DEFINITIONS LA_USE_CUDA
)
