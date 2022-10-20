
create_cuda_library(
	NAME cudaDeviceManager
	SOURCES DeviceManager.cu
)
target_compile_definitions(cudaDeviceManager PUBLIC LA_USE_CUDA)

create_cuda_library(
	NAME cudaMemoryManagerRoutines
	SOURCES MemoryManager.cu
	DEPENDENCIES
	cudaDeviceManager
)

create_cuda_library(
	NAME cudaInitializerRoutines
	SOURCES Initializer.cu
	DEPENDENCIES
		cudaDeviceManager
)

create_cuda_library(
	NAME cudaRandomRoutines
	SOURCES Random.cu
	DEPENDENCIES
		cudaDeviceManager
)

