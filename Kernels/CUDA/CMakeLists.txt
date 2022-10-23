
create_cuda_library(
	NAME cudaDeviceManager
	SOURCES DeviceManager.cu
)
target_compile_definitions(cudaDeviceManager PUBLIC LA_USE_CUDA)

create_cuda_library(
	NAME cudaWrappers
	SOURCES MemoryManager.cu Initializer.cu Random.cu BlasWrappers.cu CubWrappers.cu
	DEPENDENCIES
		cudaDeviceManager
)

