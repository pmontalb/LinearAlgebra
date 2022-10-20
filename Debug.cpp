
#include "Vector.h"

#include "Kernels/CUDA/DeviceManager.cuh"
int main()
{
	static constexpr auto Provider = la::Provider::cuBlas;
	la::Vector<float, Provider> v(10, 1.023f);
	if (!la::device::cuda::Synchronize())
		std::abort();
	if (!la::device::cuda::CheckForErrors())
		std::abort();
	std::cout << v << std::endl;

	std::cout << "Random Gaussian" << std::endl;
	v.RandomGaussian();
	std::cout << v << std::endl;

	std::cout << "Random Uniform" << std::endl;
	v.RandomUniform();
	std::cout << v << std::endl;

	std::cout << "Random Shuffle" << std::endl;
	v.RandomShuffle();
	std::cout << v << std::endl;
}
