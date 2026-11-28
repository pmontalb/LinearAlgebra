
create_cuda_library(
	NAME cudaDeviceManager
	SOURCES Cuda/DeviceManager.cu
)
target_compile_definitions(cudaDeviceManager PUBLIC LA_USE_CUDA)

create_cuda_library(
	NAME cudaWrappers
	SOURCES
		Cuda/MemoryManager.cu
		Cuda/CubWrappers.cu
		Cuda/Detail.cu
		Backend/Dense/Blas/Level1.cu
		Backend/Dense/Blas/Level2.cu
		Backend/Dense/Blas/Level3.cu
		Backend/Dense/Blas/BlasExtensions.cu
		Backend/Dense/Lapack/Lapack.cu
		Backend/Sparse/CuSparseCsrHandle.cu
		Backend/Sparse/Blas/Level1.cu
		Backend/Sparse/Blas/Level2.cu
		Backend/Sparse/Blas/Level3.cu
		Backend/Sparse/Lapack/Lapack.cu
		Backend/Sparse/Lapack/TridiagonalSolver.cu
		Kernels/Initializer.cu
		Kernels/Random.cu
		Kernels/Dense/Blas/Level1.cu
		Kernels/Dense/Blas/BlasExtensions.cu
		Kernels/Sparse/Blas/Tridiagonal/Level2.cu
		Kernels/Sparse/Blas/Tridiagonal/Level3.cu
		Kernels/Sparse/Lapack/TridiagonalSolver.cu
	DEPENDENCIES
		cudaDeviceManager
)
target_include_directories(cudaDeviceManager PRIVATE ${PROJECT_SOURCE_DIR}/LinearAlgebra)
target_include_directories(cudaWrappers PRIVATE ${PROJECT_SOURCE_DIR}/LinearAlgebra)
