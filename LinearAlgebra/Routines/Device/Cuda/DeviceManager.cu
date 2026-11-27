
#include "DeviceManager.cuh"

namespace la::device::cuda
{
	[[nodiscard]] bool Synchronize() noexcept
	{
		const auto err = cudaDeviceSynchronize();
		return err == cudaSuccess;
	}

	[[nodiscard]] bool CheckForErrors() noexcept
	{
		const auto err = cudaGetLastError();
		return err == cudaSuccess;
	}
}
