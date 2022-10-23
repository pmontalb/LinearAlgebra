
#pragma once

#include "BlasProfiler.h"

#include <fstream>

inline void Serialize(const nlohmann::json& j, const std::string& filePath) noexcept
{
	std::ofstream os(filePath);
	if (!os.is_open())
		std::abort();
	os << j << std::endl;
}

template<la::Provider ProviderT>
void Run(std::string outPath)
{
	std::size_t N[] = { 10, 20, 50, 100, 200, 500, }; //1000, 2000 };

	la::perf::Config config;
	config.nIterations = 100;
	config.nIterationsPerCycle = 1;
	config.nWarmUpIterations = 1;

	for (auto n: N)
	{
		config.N = n;

		std::cout << "N=" << n << " | running gemv<float>... ";
		{
			std::string filePath = outPath + ".gemv." + std::to_string(n) + ".float.json";
			la::perf::MatrixVectorDot<float, ProviderT> profiler(config);
			profiler.Profile();
			Serialize(profiler.ToJson(), filePath);
		}

		std::cout << "N=" << n << " | running gemv<double>... ";
		{
			std::string filePath = outPath + ".gemv." + std::to_string(n) + ".double.json";
			la::perf::MatrixVectorDot<double, ProviderT> profiler(config);
			profiler.Profile();
			Serialize(profiler.ToJson(), filePath);
		}

		std::cout << "N=" << n << " | running gemm<float>... ";
		{
			std::string filePath = outPath + ".gemm." + std::to_string(n) + ".float.json";
			la::perf::MatrixMultiply<float, ProviderT> profiler(config);
			profiler.Profile();
			Serialize(profiler.ToJson(), filePath);
		}

		std::cout << "N=" << n << " | running gemm<double>... ";
		{
			std::string filePath = outPath + ".gemm." + std::to_string(n) + ".double.json";
			la::perf::MatrixMultiply<double, ProviderT> profiler(config);
			profiler.Profile();
			Serialize(profiler.ToJson(), filePath);
		}

		std::cout << "N=" << n << " | running Tgemm<float>... ";
		{
			std::string filePath = outPath + ".tgemm." + std::to_string(n) + ".float.json";
			la::perf::MatrixTransposeMultiply<float, ProviderT> profiler(config);
			profiler.Profile();
			Serialize(profiler.ToJson(), filePath);
		}

		std::cout << "N=" << n << " | running Tgemm<double>... ";
		{
			std::string filePath = outPath + ".tgemm." + std::to_string(n) + ".double.json";
			la::perf::MatrixTransposeMultiply<double, ProviderT> profiler(config);
			profiler.Profile();
			Serialize(profiler.ToJson(), filePath);
		}

		std::cout << "N=" << n << " | running lu<float>... ";
		{
			std::string filePath = outPath + ".lu." + std::to_string(n) + ".float.json";
			la::perf::DenseSolver<float, ProviderT, la::LuDenseSolver<float, ProviderT>> profiler(config);
			profiler.Profile();
			Serialize(profiler.ToJson(), filePath);
		}

		std::cout << "N=" << n << " | running lu<double>... ";
		{
			std::string filePath = outPath + ".lu." + std::to_string(n) + ".double.json";
			la::perf::DenseSolver<double, ProviderT, la::LuDenseSolver<double, ProviderT>> profiler(config);
			profiler.Profile();
			Serialize(profiler.ToJson(), filePath);
		}

		std::cout << "N=" << n << " | running qr<float>... ";
		{
			std::string filePath = outPath + ".qr." + std::to_string(n) + ".float.json";
			la::perf::DenseSolver<float, ProviderT, la::QrDenseSolver<float, ProviderT>> profiler(config);
			profiler.Profile();
			Serialize(profiler.ToJson(), filePath);
		}

		std::cout << "N=" << n << " | running qr<double>... ";
		{
			std::string filePath = outPath + ".qr." + std::to_string(n) + ".double.json";
			la::perf::DenseSolver<double, ProviderT, la::QrDenseSolver<double, ProviderT>> profiler(config);
			profiler.Profile();
			Serialize(profiler.ToJson(), filePath);
		}
	}
}
