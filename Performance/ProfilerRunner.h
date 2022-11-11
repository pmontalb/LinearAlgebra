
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

enum class Task
{
	None,
	Dot,
	Multiply,
	SparseDot,
	SparseMultiply,
	BatchedDot,
	BatchedMultiply,
	BatchedSparseDot,
	BatchedSparseMultiply,
	TridiagonalDot,
	TridiagonalMultiply,
	LuSolve,
	QrSolve,
	SparseSolve,
	TridiagonalSolveThomas,
	TridiagonalSolveLu,
	BatchedTridiagonalSolve,
	COUNT
};

static constexpr const char* ToString(const Task task)
{
	switch (task)
	{
		case Task::None:
			return "None";
		case Task::Dot:
			return "Dot";
		case Task::Multiply:
			return "Multiply";
		case Task::SparseDot:
			return "SparseDot";
		case Task::SparseMultiply:
			return "SparseMultiply";
		case Task::BatchedDot:
			return "BatchedDot";
		case Task::BatchedMultiply:
			return "BatchedMultiply";
		case Task::BatchedSparseDot:
			return "BatchedSparseDot";
		case Task::BatchedSparseMultiply:
			return "BatchedSparseMultiply";
		case Task::TridiagonalDot:
			return "TridiagonalDot";
		case Task::TridiagonalMultiply:
			return "TridiagonalMultiply";
		case Task::LuSolve:
			return "LuSolve";
		case Task::QrSolve:
			return "QrSolve";
		case Task::SparseSolve:
			return "SparseSolve";
		case Task::TridiagonalSolveThomas:
			return "TridiagonalSolveThomas";
		case Task::TridiagonalSolveLu:
			return "TridiagonalSolveLu";
		case Task::BatchedTridiagonalSolve:
			return "BatchedTridiagonalSolve";
		default:
			return "?";
	}
}

static constexpr const char* ToString(const la::MathDomain domain)
{
	switch (domain)
	{
		case la::MathDomain::Null:
			return "Null";
		case la::MathDomain::Int:
			return "Int";
		case la::MathDomain::Float:
			return "Float";
		case la::MathDomain::Double:
			return "Double";
		case la::MathDomain::UnsignedChar:
			return "UnsignedChar";
		default:
			return "?";
	}
}

static inline Task GetTask(const std::string& taskStr) noexcept
{
	for (auto task = 0; task < static_cast<int>(Task::COUNT); ++task)
		if (taskStr == ToString(static_cast<Task>(task)))
			return static_cast<Task>(task);

	std::cerr << "task=" << taskStr << " is unsupported" << std::endl;
	std::exit(1);
}

static inline la::MathDomain GetMathDomain(const std::string& domainStr) noexcept
{
	if (domainStr == "float" || domainStr == "f" || domainStr == "single" || domainStr == "s")
		return la::MathDomain::Float;
	if (domainStr == "double" || domainStr == "d")
		return la::MathDomain::Double;

	std::cerr << "domain=" << domainStr << " is unsupported" << std::endl;
	std::exit(1);
}

static constexpr std::array<std::size_t, 10> GetSizes(const Task task)
{
	switch (task)
	{
		case Task::Dot:
			return { { 10, 20, 50, 100, 200, 500, 750, 1000, 1500, 2000 } };
		case Task::Multiply:
			return { { 10, 20, 50, 100, 200, 500, 750, 1000, 1500, 2000 } };
		case Task::SparseDot:
			return { { 10, 20, 50, 100, 200, 500, 750, 1000, 1500, 2000 } };
		case Task::SparseMultiply:
			return { { 10, 20, 50, 100, 200, 500, 750, 1000, 1500, 2000 } };
		case Task::BatchedDot:
			return { { 10, 20, 50, 100, 200, 250, 300, 350, 450, 500 } };
		case Task::BatchedMultiply:
			return { { 10, 20, 50, 75, 100, 150, 200, 250, 300, 350 } };
		case Task::BatchedSparseDot:
			return { { 10, 20, 50, 100, 200, 500, 750, 1000, 1500, 2000 } };
		case Task::BatchedSparseMultiply:
			return { { 10, 20, 50, 75, 100, 150, 200, 250, 300, 350 } };
		case Task::TridiagonalDot:
			return { { 10, 20, 50, 100, 200, 500, 750, 1000, 1500, 2000 } };
		case Task::TridiagonalMultiply:
			return { { 10, 20, 50, 100, 200, 500, 750, 1000, 1500, 2000 } };
		case Task::LuSolve:
			return { { 10, 20, 50, 100, 200, 500, 750, 1000, 1500, 2000 } };
		case Task::QrSolve:
			return { { 10, 20, 50, 100, 200, 500, 750, 1000, 1500, 2000 } };
		case Task::SparseSolve:
			return { { 10, 20, 25, 30, 35, 40, 45, 50, 55, 60 } };
		case Task::TridiagonalSolveThomas:
		case Task::TridiagonalSolveLu:
		case Task::BatchedTridiagonalSolve:
			return { { 10, 20, 50, 100, 200, 500, 750, 1000, 1500, 2000 } };
		default:
			return {};
	}
}

template<const Task TaskT, typename T, la::Provider ProviderT>
decltype(auto) GetProfiler(const la::perf::Config& config)
{
	if constexpr (TaskT == Task::Dot)
		return la::perf::MatrixVectorDot<T, ProviderT>(config);
	else if constexpr (TaskT == Task::Multiply)
		return la::perf::MatrixMultiply<T, ProviderT>(config);
	else if constexpr (TaskT == Task::SparseDot)
		return la::perf::SparseMatrixVectorDot<T, ProviderT>(config);
	else if constexpr (TaskT == Task::SparseMultiply)
		return la::perf::SparseMatrixMultiply<T, ProviderT>(config);
	else if constexpr (TaskT == Task::BatchedDot)
		return la::perf::CubeVectorDot<T, ProviderT>(config);
	else if constexpr (TaskT == Task::BatchedMultiply)
		return la::perf::CubeMultiply<T, ProviderT>(config);
	else if constexpr (TaskT == Task::BatchedSparseDot)
		return la::perf::SparseCubeVectorDot<T, ProviderT>(config);
	else if constexpr (TaskT == Task::BatchedSparseMultiply)
		return la::perf::SparseCubeMultiply<T, ProviderT>(config);
	else if constexpr (TaskT == Task::TridiagonalDot)
		return la::perf::TridiagonalMatrixVectorDot<T, ProviderT>(config);
	else if constexpr (TaskT == Task::TridiagonalMultiply)
		return la::perf::TridiagonalMatrixMultiply<T, ProviderT>(config);
	else if constexpr (TaskT == Task::LuSolve)
		return la::perf::DenseSolver<T, ProviderT, la::LuDenseSolver<T, ProviderT>>(config);
	else if constexpr (TaskT == Task::QrSolve)
		return la::perf::DenseSolver<T, ProviderT, la::QrDenseSolver<T, ProviderT>>(config);
	else if constexpr (TaskT == Task::SparseSolve)
	{
		if constexpr (ProviderT == la::Provider::Mkl)
#ifdef LA_USE_MKL
			return la::perf::SparseSolver<T, ProviderT, la::PardisoLuSparseSolver<T, ProviderT>>(config);
#else
			StaticAssertFail<ProviderT>();
#endif
		else if constexpr (ProviderT == la::Provider::cuBlas)
#ifdef LA_USE_CUDA
			return la::perf::SparseSolver<T, ProviderT, la::QrSparseSolver<T, ProviderT>>(config);
#else
			StaticAssertFail<ProviderT>();
#endif
		else
			StaticAssertFail<ProviderT>();
	}
	else if constexpr (TaskT == Task::TridiagonalSolveThomas)
		return la::perf::TridiagonalSolver<T, ProviderT, la::ThomasTridiagonalSolver<T, ProviderT>>(config);
	else if constexpr (TaskT == Task::TridiagonalSolveLu)
		return la::perf::TridiagonalSolver<T, ProviderT, la::LuTridiagonalSolver<T, ProviderT>>(config);
	else if constexpr (TaskT == Task::BatchedTridiagonalSolve)
#ifdef LA_USE_CUDA
		return la::perf::BatchedTridiagonalSolver<T, ProviderT>(config);
#else
		StaticAssertFail<ProviderT>();
#endif
	else
	{
		std::exit(1);
	}
}

template<la::MathDomain DomainT, la::Provider ProviderT, Task TaskT>
void Run(std::string outPath)
{
	la::perf::Config config;
	config.nIterations = 100;
	config.nIterationsPerCycle = 1;
	config.nWarmUpIterations = 1;

	using Real = typename la::DomainTraits<DomainT>::Type;
	const auto sizes = GetSizes(TaskT);
	for (auto size : sizes)
	{
		config.N = size;

		std::string filePath = outPath + "." + ToString(TaskT) + "." + std::to_string(size) + "." + ToString(DomainT) + ".json";
		auto profiler = GetProfiler<TaskT, Real, ProviderT>(config);
		profiler.Profile();
		Serialize(profiler.ToJson(), filePath);
	}
}

template<la::Provider ProviderT>
void Main(int argc, char** argv)
{
	if (argc < 4)
		std::exit(1);

	const std::string outPath = argv[1];
	const auto task = GetTask(argv[2]);

#define TASK_RUNNER(TASK)                                                                                                                                                                              \
	if (GetMathDomain(argv[3]) == la::MathDomain::Float)                                                                                                                                               \
		Run<la::MathDomain::Float, ProviderT, TASK>(outPath);                                                                                                                                          \
	else if (GetMathDomain(argv[3]) == la::MathDomain::Double)                                                                                                                                         \
		Run<la::MathDomain::Double, ProviderT, TASK>(outPath);                                                                                                                                         \
	else                                                                                                                                                                                               \
		std::exit(1);

#define CASE_RUNNER(TASK)                                                                                                                                                                              \
	case TASK:                                                                                                                                                                                         \
		TASK_RUNNER(TASK);                                                                                                                                                                             \
		break

	switch (task)
	{
		CASE_RUNNER(Task::Dot);
		CASE_RUNNER(Task::Multiply);
		CASE_RUNNER(Task::SparseDot);
		CASE_RUNNER(Task::SparseMultiply);
		CASE_RUNNER(Task::BatchedDot);
		CASE_RUNNER(Task::BatchedMultiply);
		CASE_RUNNER(Task::BatchedSparseDot);
		CASE_RUNNER(Task::BatchedSparseMultiply);
		CASE_RUNNER(Task::TridiagonalDot);
		CASE_RUNNER(Task::TridiagonalMultiply);
		CASE_RUNNER(Task::LuSolve);
		CASE_RUNNER(Task::QrSolve);
		CASE_RUNNER(Task::SparseSolve);
		CASE_RUNNER(Task::TridiagonalSolveThomas);
		CASE_RUNNER(Task::TridiagonalSolveLu);
#ifdef LA_USE_CUDA
		CASE_RUNNER(Task::BatchedTridiagonalSolve);
#endif
		default:
			std::cerr << "task=" << ToString(task) << " not implemented" << std::endl;
			std::exit(1);
	}

	std::exit(0);
}
