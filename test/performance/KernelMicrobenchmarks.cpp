#include "IgnoreWarning.h"

#if defined(LA_USE_EIGEN) && defined(__GNUC__) && !defined(__clang__)
IGNORE_WARNING_PUSH()
IGNORE_WARNING("-Wnull-dereference")
IGNORE_WARNING("-Wfloat-equal")
IGNORE_WARNING("-Wnoexcept")
IGNORE_WARNING("-Wunused-const-variable")
#endif

#include "Routines/Host/Backend/Dense/Blas/Level1.h"
#include "Routines/Host/Backend/Dense/Blas/Level2.h"
#include "Routines/Host/Backend/Dense/Blas/Level3.h"
#include "Routines/Host/Backend/Dense/Lapack/Lapack.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Routines/Host/Kernels/Dense/Blas/Level2.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level3.h"
#include "Routines/Host/Kernels/Dense/Lapack/Lapack.h"
#include "Routines/Host/Kernels/Sparse/Lapack/TridiagonalSolver.h"
#include "Routines/Host/Kernels/Sparse/Lapack/IterativeSolvers.h"
#include "Routines/Host/Kernels/Sparse/Sparse.h"
#include "../../LinearAlgebra/LinearAlgebra.h"

#include <Profiler.h>

#if defined(LA_USE_CUDA)
__START_IGNORING_WARNINGS__
	#include <cublas_v2.h>
	#include <cuda_runtime.h>
	#include <cusolverDn.h>
__STOP_IGNORING_WARNINGS__

namespace la::routines::cuda::detail
{
	const cublasHandle_t& CublasHandle();
	const cusolverDnHandle_t& CusolverDenseHandle();
}	 // namespace la::routines::cuda::detail
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{
	constexpr la::MemoryDomain HostDomain() noexcept
	{
#if defined(LA_USE_MKL)
		return la::MemoryDomain::Host;
#elif defined(LA_USE_AOCL)
		return la::MemoryDomain::Host;
#elif defined(LA_USE_OPENBLAS)
		return la::MemoryDomain::Host;
#else
		return la::MemoryDomain::Host;
#endif
	}

	constexpr const char* BackendName() noexcept
	{
#if defined(LA_USE_MKL)
		return "MKL";
#elif defined(LA_USE_AOCL)
		return "AOCL";
#elif defined(LA_USE_OPENBLAS)
		return "OpenBLAS";
#elif defined(LA_USE_EIGEN)
		return "Eigen";
#else
		return "Host";
#endif
	}

	struct BenchConfig : public perf::Config
	{
		std::size_t size = 64;
	};

	template<typename Fn>
	class LambdaProfiler : public perf::Profiler<LambdaProfiler<Fn>, BenchConfig>
	{
		friend class perf::Profiler<LambdaProfiler<Fn>, BenchConfig>;

	public:
		LambdaProfiler(const BenchConfig& config, Fn fn) noexcept : perf::Profiler<LambdaProfiler<Fn>, BenchConfig>(config), _fn(fn) {}

	private:
		void OnStartImpl() noexcept {}
		void OnEndImpl() noexcept {}
		void RunImpl() noexcept { _fn(); }

		Fn _fn;
	};

	[[nodiscard]] double ComputeMode(const std::vector<double>& obs, const double scaleMultiplier) noexcept
	{
		if (obs.empty())
			return 0.0;
		const auto [minIt, maxIt] = std::minmax_element(obs.begin(), obs.end());
		const double minVal = *minIt * scaleMultiplier;
		const double maxVal = *maxIt * scaleMultiplier;
		if (maxVal <= minVal)
			return minVal;

		constexpr std::size_t numBins = 50;
		std::vector<std::size_t> counts(numBins, 0);
		const double binWidth = (maxVal - minVal) / static_cast<double>(numBins);
		for (const double raw : obs)
		{
			const double v = raw * scaleMultiplier;
			const std::size_t idx = std::min(static_cast<std::size_t>((v - minVal) / binWidth), numBins - 1);
			++counts[idx];
		}
		const auto bestIt = std::max_element(counts.begin(), counts.end());
		const std::size_t bestIdx = static_cast<std::size_t>(bestIt - counts.begin());
		return minVal + (static_cast<double>(bestIdx) + 0.5) * binWidth;
	}

	[[nodiscard]] const char* TimeUnitStr(const perf::TimeScale scale) noexcept
	{
		switch (scale)
		{
			case perf::TimeScale::Nanoseconds:
				return "ns";
			case perf::TimeScale::Microseconds:
				return "us";
			case perf::TimeScale::Milliseconds:
				return "ms";
			case perf::TimeScale::Seconds:
				return "s";
			default:
				return "ns";
		}
	}

	[[nodiscard]] std::string Fmt(const double val, const char* unit)
	{
		std::ostringstream oss;
		oss << std::fixed << std::setprecision(2) << val << " " << unit;
		return oss.str();
	}

	template<typename Fn>
	void RunBench(const std::string& routine, const std::string& layer, const std::size_t size, const std::size_t nIterations, const std::size_t nIterationsPerCycle, Fn fn,
				  const char* filterRoutine = nullptr, const std::size_t filterSize = 0)
	{
		if (filterRoutine != nullptr && routine != filterRoutine)
			return;
		if (filterSize != 0 && size != filterSize)
			return;
		BenchConfig cfg {};
		cfg.size = size;
		cfg.nWarmUpIterations = (size <= 256) ? 50 : ((size <= 1024) ? 5 : 2);
		cfg.nIterations = nIterations;
		cfg.nIterationsPerCycle = nIterationsPerCycle;

		LambdaProfiler<Fn> profiler(cfg, fn);
		profiler.Profile();

		const auto& perfObj = profiler.GetPerformance();
		const double mean = perfObj.GetAverage();
		const double stddev = perfObj.GetStandardDeviation();
		const double mode = ComputeMode(perfObj.GetRawObservations(), perfObj.GetTimeScaleMultiplier());
		const char* unit = TimeUnitStr(perfObj.GetTimeScale());

		std::cout << "| " << BackendName() << " | " << routine << " | " << layer << " | " << size << " | " << Fmt(mean, unit) << " | " << Fmt(mode, unit) << " | " << Fmt(stddev, unit)
				  << " |\n";
	}

	template<std::size_t N, la::MemoryDomain P, typename RunFn>
	void RunStaticExtentBenchmarks(RunFn&& run)
	{
		// Level 1 (static inline std::array storage)
		{
			la::Vector<double, P, N> x {};
			la::Vector<double, P, N> y {};
			for (std::size_t i = 0; i < N; ++i)
			{
				x[i] = static_cast<double>(i + 1) * 0.001;
				y[i] = static_cast<double>(N - i) * 0.001;
			}

			constexpr std::size_t iters1 = 300;
			constexpr std::size_t inner1 = 200;

			run("Dot", "KernelStatic", N, iters1, inner1,
				[&]() noexcept
				{
					auto res = la::host::kernel::Dot(x.Data(), y.Data(), N);
					perf::DoNotOptimize(res);
				});
			run("Dot", "BackendStatic", N, iters1, inner1,
				[&]() noexcept
				{
					auto res = la::host::cblas::Dot(x, y);
					perf::DoNotOptimize(res);
				});

			run("EuclideanNorm", "KernelStatic", N, iters1, inner1,
				[&]() noexcept
				{
					auto res = la::host::kernel::EuclideanNorm(x.Data(), N);
					perf::DoNotOptimize(res);
				});
			run("EuclideanNorm", "BackendStatic", N, iters1, inner1,
				[&]() noexcept
				{
					auto res = la::host::cblas::EuclideanNorm(x);
					perf::DoNotOptimize(res);
				});

			run("AbsoluteSum", "KernelStatic", N, iters1, inner1,
				[&]() noexcept
				{
					auto res = la::host::kernel::AbsoluteSum(x.Data(), N);
					perf::DoNotOptimize(res);
				});
			run("AbsoluteSum", "BackendStatic", N, iters1, inner1,
				[&]() noexcept
				{
					auto res = la::host::cblas::AbsoluteSum(x);
					perf::DoNotOptimize(res);
				});

			run("Axpy", "KernelStatic", N, iters1, inner1,
				[&]() noexcept
				{
					la::host::kernel::ScaledMultiplyAddEqual(y.Data(), x.Data(), 0.001, N);
					perf::DoNotOptimize(y.Data());
				});
			run("Axpy", "BackendStatic", N, iters1, inner1,
				[&]() noexcept
				{
					la::host::cblas::ScaledMultiplyAddEqual(y, x, 0.001);
					perf::DoNotOptimize(y.Data());
				});

			run("Scale", "KernelStatic", N, iters1, inner1,
				[&]() noexcept
				{
					la::host::kernel::Scale(y.Data(), 1.0001, N);
					perf::DoNotOptimize(y.Data());
				});
			run("Scale", "BackendStatic", N, iters1, inner1,
				[&]() noexcept
				{
					la::host::cblas::Scale(y, 1.0001);
					perf::DoNotOptimize(y.Data());
				});
		}

		// Level 2 (static inline std::array storage)
		{
			la::ColumnWiseMatrix<double, P, N, N> A {};
			la::Vector<double, P, N> x {};
			la::Vector<double, P, N> y {};
			for (std::size_t r = 0; r < N; ++r)
			{
				x[r] = 1.0;
				y[r] = 0.0;
				for (std::size_t c = 0; c < N; ++c)
					A(r, c) = (r == c) ? 10.0 : 0.1;
			}

			constexpr std::size_t iters2 = 200;
			constexpr std::size_t inner2 = (N <= 16) ? 100 : 50;

			run("Gemv", "KernelStatic", N, iters2, inner2,
				[&]() noexcept
				{
					la::host::kernel::Dot(y.Data(), A.Data(), x.Data(), A.Rows(), A.Cols(), A.RowStride(), A.ColStride(), 1.0, 0.0);
					perf::DoNotOptimize(y.Data());
				});
			run("Gemv", "BackendStatic", N, iters2, inner2,
				[&]() noexcept
				{
					la::host::cblas::Dot(y, A, x, 1.0, 0.0);
					perf::DoNotOptimize(y.Data());
				});
			run("TriangularSolve", "BackendStatic", N, iters2, inner2,
				[&]() noexcept
				{
					y.CopyFrom(x);
					la::host::cblas::TriangularSolve<la::TriangularMatrixType::Lower, la::DiagonalType::NonUnit>(y, A);
					perf::DoNotOptimize(y.Data());
				});
		}

		// Level 3 (static inline std::array storage)
		{
			la::ColumnWiseMatrix<double, P, N, N> A {};
			la::ColumnWiseMatrix<double, P, N, N> B {};
			la::ColumnWiseMatrix<double, P, N, N> C {};
			A.Fill(1.0);
			B.Fill(0.5);
			la::Zero(C);

			constexpr std::size_t iters3 = 100;
			constexpr std::size_t inner3 = (N <= 16) ? 50 : 10;

			run("Gemm", "KernelStatic", N, iters3, inner3,
				[&]() noexcept
				{
					la::host::kernel::Multiply(C.Data(), A.Data(), B.Data(), C.Rows(), C.Cols(), A.Cols(), C.RowStride(), C.ColStride(), A.RowStride(), A.ColStride(), B.RowStride(), B.ColStride(), 1.0, 0.0);
					perf::DoNotOptimize(C.Data());
				});
			run("Gemm", "BackendStatic", N, iters3, inner3,
				[&]() noexcept
				{
					la::host::cblas::Multiply(C, A, B, 1.0, 0.0);
					perf::DoNotOptimize(C.Data());
				});
		}

		// LAPACK (static inline std::array storage)
		{
			la::ColumnWiseMatrix<double, P, N, N> Aorig {};
			la::ColumnWiseMatrix<double, P, N, N> Awork {};
			la::Vector<int, P, N> piv {};
			la::Vector<double, P, N> tau {};
			for (std::size_t r = 0; r < N; ++r)
				for (std::size_t c = 0; c < N; ++c)
					Aorig(r, c) = (r == c) ? 10.0 : 0.05;

			constexpr std::size_t itersLap = (N <= 32) ? 80 : 30;
			constexpr std::size_t innerLap = (N <= 8) ? 20 : ((N <= 32) ? 5 : 1);

			run("PluFactor", "KernelStatic", N, itersLap, innerLap,
				[&]() noexcept
				{
					Awork.CopyFrom(Aorig);
					auto ok = la::host::kernel::plu::Factor(Awork.Data(), piv.Data(), Awork.Rows(), Awork.LeadingDimension());
					perf::DoNotOptimize(ok);
				});
			run("PluFactor", "BackendStatic", N, itersLap, innerLap,
				[&]() noexcept
				{
					Awork.CopyFrom(Aorig);
#if defined(LA_USE_EIGEN)
					using StaticMat = Eigen::Matrix<double, static_cast<int>(N), static_cast<int>(N)>;
					Eigen::Map<StaticMat> aMap(Awork.Data());
					Eigen::PartialPivLU<Eigen::Ref<StaticMat>> lu(aMap);
					perf::DoNotOptimize(lu.rows());
#else
					auto ok = la::host::lapacke::plu::Factor(Awork, piv);
					perf::DoNotOptimize(ok);
#endif
				});

			run("CholeskyFactor", "KernelStatic", N, itersLap, innerLap,
				[&]() noexcept
				{
					Awork.CopyFrom(Aorig);
					auto ok = la::host::kernel::chol::Factor(Awork.Data(), Awork.Rows(), Awork.LeadingDimension());
					perf::DoNotOptimize(ok);
				});
			run("CholeskyFactor", "BackendStatic", N, itersLap, innerLap,
				[&]() noexcept
				{
					Awork.CopyFrom(Aorig);
#if defined(LA_USE_EIGEN)
					using StaticMat = Eigen::Matrix<double, static_cast<int>(N), static_cast<int>(N)>;
					Eigen::Map<StaticMat> aMap(Awork.Data());
					Eigen::LLT<Eigen::Ref<StaticMat>> llt(aMap);
					perf::DoNotOptimize(llt.info());
#else
					auto ok = la::host::lapacke::chol::Factor(Awork);
					perf::DoNotOptimize(ok);
#endif
				});

			run("QrFactor", "KernelStatic", N, itersLap, innerLap,
				[&]() noexcept
				{
					Awork.CopyFrom(Aorig);
					(void)la::host::kernel::qr::Factor(Awork.Data(), tau.Data(), Awork.Rows(), Awork.LeadingDimension());
					perf::DoNotOptimize(Awork.Data());
				});
			run("QrFactor", "BackendStatic", N, itersLap, innerLap,
				[&]() noexcept
				{
					Awork.CopyFrom(Aorig);
#if defined(LA_USE_EIGEN)
					using StaticMat = Eigen::Matrix<double, static_cast<int>(N), static_cast<int>(N)>;
					Eigen::Map<StaticMat> aMap(Awork.Data());
					Eigen::HouseholderQR<Eigen::Ref<StaticMat>> qr(aMap);
					perf::DoNotOptimize(qr.rows());
#else
					auto ok = la::host::lapacke::qr::Factor(Awork, tau);
					perf::DoNotOptimize(ok);
#endif
				});

			la::Vector<double, P, N> sigma {};
			la::ColumnWiseMatrix<double, P, N, N> U {};
			la::ColumnWiseMatrix<double, P, N, N> VT {};
			constexpr std::size_t svdIters = (N <= 32) ? 50 : 10;
			constexpr std::size_t svdInner = (N <= 8) ? 20 : ((N <= 32) ? 2 : 1);
			run("SvdFactor", "KernelStatic", N, svdIters, svdInner,
				[&]() noexcept
				{
					Awork.CopyFrom(Aorig);
					(void)la::host::kernel::svd::Factor(Awork.Data(), sigma.Data(), U.Data(), VT.Data(), Awork.Rows(), Awork.Cols(), Awork.LeadingDimension(), U.LeadingDimension(), VT.LeadingDimension());
					perf::DoNotOptimize(sigma.Data());
				});
			run("SvdFactor", "BackendStatic", N, svdIters, svdInner,
				[&]() noexcept
				{
					Awork.CopyFrom(Aorig);
					auto ok = la::host::lapacke::svd::Factor(Awork, sigma, U, VT);
					perf::DoNotOptimize(ok);
				});
		}
	}

	template<la::MemoryDomain P, std::size_t... Ns, typename RunFn>
	void RunAllStaticExtentBenchmarks(std::index_sequence<Ns...>, RunFn&& run)
	{
		(RunStaticExtentBenchmarks<Ns, P>(run), ...);
	}
}	 // namespace

int main(int argc, char** argv)
{
	const char* filterRoutine = (argc > 1) ? argv[1] : nullptr;
	const std::size_t filterSize = (argc > 2) ? std::stoul(argv[2]) : 0;
	const char* filterLayer = (argc > 3) ? argv[3] : nullptr;
	const auto run = [&](const std::string& routine, const std::string& layer, const std::size_t size, const std::size_t nIterations, const std::size_t nIterationsPerCycle, auto fn)
	{
		if (filterLayer != nullptr && layer != filterLayer)
			return;
		RunBench(routine, layer, size, nIterations, nIterationsPerCycle, fn, filterRoutine, filterSize);
	};
	constexpr auto P = HostDomain();
	{
		la::Vector<double, P> w1(4096);
		la::Vector<double, P> w2(4096);
		w1.Fill(1.0);
		w2.Fill(2.0);
		for (int i = 0; i < 5000; ++i)
		{
			auto r = la::host::kernel::Dot(w1.Data(), w2.Data(), 4096);
			perf::DoNotOptimize(r);
		}
	}
#if defined(LA_USE_CUDA)
	{
		la::Vector<double, la::MemoryDomain::Device> dWarm(64);
		dWarm.Fill(1.0);
		perf::DoNotOptimize(la::routines::cuda::detail::CublasHandle());
		perf::DoNotOptimize(la::routines::cuda::detail::CusolverDenseHandle());
		cudaDeviceSynchronize();
	}
#endif
	std::cout << "| Backend | Routine | Layer | N | Mean | Mode | StdDev |\n";
	std::cout << "|---|---|---|---:|---:|---:|---:|\n";

	RunAllStaticExtentBenchmarks<P>(std::index_sequence<2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 32, 64> {}, run);

	constexpr std::array<std::size_t, 19> benchSizes = { 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192 };

	// Level 1
	for (const std::size_t n : benchSizes)
	{
		la::Vector<double, P> x(n);
		la::Vector<double, P> y(n);
		for (std::size_t i = 0; i < n; ++i)
		{
			x[i] = static_cast<double>(i + 1) * 0.001;
			y[i] = static_cast<double>(n - i) * 0.001;
		}

		const std::size_t iters1 = (n <= 512) ? 300 : ((n <= 2048) ? 200 : 100);
		const std::size_t inner = (n <= 512) ? 200 : ((n <= 2048) ? 50 : 20);
		const double* const px = x.Data();
		const double* const py = y.Data();
		double* const pyMut = y.Data();
		const std::size_t nVal = n;
		run("Dot", "Kernel", n, iters1, inner,
				 [px, py, nVal]() noexcept
				 {
					 auto res = la::host::kernel::Dot(px, py, nVal);
					 perf::DoNotOptimize(res);
				 });
		run("Dot", "Backend", n, iters1, inner,
				 [&]() noexcept
				 {
					 auto res = la::host::cblas::Dot(x, y);
					 perf::DoNotOptimize(res);
				 });

		run("EuclideanNorm", "Kernel", n, iters1, inner,
				 [px, nVal]() noexcept
				 {
					 auto res = la::host::kernel::EuclideanNorm(px, nVal);
					 perf::DoNotOptimize(res);
				 });
		run("EuclideanNorm", "Backend", n, iters1, inner,
				 [&]() noexcept
				 {
					 auto res = la::host::cblas::EuclideanNorm(x);
					 perf::DoNotOptimize(res);
				 });

		run("AbsoluteSum", "Kernel", n, iters1, inner,
				 [px, nVal]() noexcept
				 {
					 auto res = la::host::kernel::AbsoluteSum(px, nVal);
					 perf::DoNotOptimize(res);
				 });
		run("AbsoluteSum", "Backend", n, iters1, inner,
				 [&]() noexcept
				 {
					 auto res = la::host::cblas::AbsoluteSum(x);
					 perf::DoNotOptimize(res);
				 });

		run("Axpy", "Kernel", n, iters1, inner,
				 [pyMut, px, nVal]() noexcept
				 {
					 la::host::kernel::ScaledMultiplyAddEqual(pyMut, px, 0.001, nVal);
					 perf::DoNotOptimize(pyMut);
				 });
		run("Axpy", "Backend", n, iters1, inner,
				 [&]() noexcept
				 {
					 la::host::cblas::ScaledMultiplyAddEqual(y, x, 0.001);
					 perf::DoNotOptimize(y.Data());
				 });

		run("Scale", "Kernel", n, iters1, inner,
				 [pyMut, nVal]() noexcept
				 {
					 la::host::kernel::Scale(pyMut, 1.0001, nVal);
					 perf::DoNotOptimize(pyMut);
				 });
		run("Scale", "Backend", n, iters1, inner,
				 [&]() noexcept
				 {
					 la::host::cblas::Scale(y, 1.0001);
					 perf::DoNotOptimize(y.Data());
				 });

#if defined(LA_USE_CUDA)
		{
			constexpr auto CudaP = la::MemoryDomain::Device;
			la::Vector<double, CudaP> dX(n);
			la::Vector<double, CudaP> dY(n);
			dX.CopyFrom(std::vector<double>(x.Data(), x.Data() + n));
			dY.CopyFrom(std::vector<double>(y.Data(), y.Data() + n));
			const auto cublasHandle = la::routines::cuda::detail::CublasHandle();
			const int cublasN = static_cast<int>(n);
			const double axpyAlpha = 0.001;
			const double scaleAlpha = 1.0001;
			const std::size_t cudaInner = (n <= 512) ? 20 : 10;

			run("Dot", "cuBLAS", n, 50, cudaInner,
					 [&]() noexcept
					 {
						 double res = 0.0;
						 cublasDdot(cublasHandle, cublasN, dX.Data(), 1, dY.Data(), 1, &res);
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(res);
					 });
			run("EuclideanNorm", "cuBLAS", n, 50, cudaInner,
					 [&]() noexcept
					 {
						 double res = 0.0;
						 cublasDnrm2(cublasHandle, cublasN, dX.Data(), 1, &res);
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(res);
					 });
			run("AbsoluteSum", "cuBLAS", n, 50, cudaInner,
					 [&]() noexcept
					 {
						 double res = 0.0;
						 cublasDasum(cublasHandle, cublasN, dX.Data(), 1, &res);
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(res);
					 });
			run("Axpy", "cuBLAS", n, 50, cudaInner,
					 [&]() noexcept
					 {
						 cublasDaxpy(cublasHandle, cublasN, &axpyAlpha, dX.Data(), 1, dY.Data(), 1);
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(dY.Data());
					 });
			run("Scale", "cuBLAS", n, 50, cudaInner,
					 [&]() noexcept
					 {
						 cublasDscal(cublasHandle, cublasN, &scaleAlpha, dY.Data(), 1);
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(dY.Data());
					 });
		}
#endif
	}

	// Level 2
	for (const std::size_t n : benchSizes)
	{
		la::ColumnWiseMatrix<double, P> A(n, n);
		la::Vector<double, P> x(n);
		la::Vector<double, P> y(n);
		for (std::size_t r = 0; r < n; ++r)
		{
			x[r] = 1.0;
			y[r] = 0.0;
			for (std::size_t c = 0; c < n; ++c)
				A(r, c) = (r == c) ? 10.0 : 0.1;
		}

		const std::size_t iters2 = (n <= 64) ? 200 : ((n <= 512) ? 100 : ((n <= 2048) ? 20 : 5));
		const std::size_t inner2 = (n <= 16) ? 100 : ((n <= 64) ? 50 : ((n <= 256) ? 10 : 1));
		run("Gemv", "Kernel", n, iters2, inner2,
				 [&]() noexcept
				 {
					 la::host::kernel::Dot(y.Data(), A.Data(), x.Data(), A.Rows(), A.Cols(), A.RowStride(), A.ColStride(), 1.0, 0.0);
					 perf::DoNotOptimize(y.Data());
				 });
		run("Gemv", "Backend", n, iters2, inner2,
				 [&]() noexcept
				 {
					 la::host::cblas::Dot(y, A, x, 1.0, 0.0);
					 perf::DoNotOptimize(y.Data());
				 });

		run("TriangularSolve", "Backend", n, iters2, inner2,
				 [&]() noexcept
				 {
					 y.CopyFrom(x);
					 la::host::cblas::TriangularSolve<la::TriangularMatrixType::Lower, la::DiagonalType::NonUnit>(y, A);
					 perf::DoNotOptimize(y.Data());
				 });

#if defined(LA_USE_CUDA)
		{
			constexpr auto CudaP = la::MemoryDomain::Device;
			la::ColumnWiseMatrix<double, CudaP> dA(n, n);
			la::Vector<double, CudaP> dX(n);
			la::Vector<double, CudaP> dY(n);
			dA.CopyFrom(std::vector<double>(A.Data(), A.Data() + n * n));
			dX.CopyFrom(std::vector<double>(x.Data(), x.Data() + n));
			dY.CopyFrom(std::vector<double>(y.Data(), y.Data() + n));
			const auto cublasHandle = la::routines::cuda::detail::CublasHandle();
			const int cublasN = static_cast<int>(n);
			const int cublasLda = static_cast<int>(dA.LeadingDimension());

			run("Gemv", "cuBLAS", n, (n <= 1024) ? 50 : 10, (n <= 512) ? 5 : 1,
					 [&]() noexcept
					 {
						 dA.Dot(dY, dX, la::MatrixOperation::NoOp, 1.0, 0.0);
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(dY.Data());
					 });
			run("TriangularSolve", "cuBLAS", n, (n <= 1024) ? 50 : 10, (n <= 512) ? 5 : 1,
					 [&]() noexcept
					 {
						 dY.CopyFrom(dX);
						 cublasDtrsv(cublasHandle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, cublasN, dA.Data(), cublasLda, dY.Data(), 1);
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(dY.Data());
					 });
		}
#endif
	}

	// Level 3
	for (const std::size_t n : benchSizes)
	{
		la::ColumnWiseMatrix<double, P> A(n, n);
		la::ColumnWiseMatrix<double, P> B(n, n);
		la::ColumnWiseMatrix<double, P> C(n, n);
		A.Fill(1.0);
		B.Fill(0.5);
		la::Zero(C);

#if defined(LA_USE_EIGEN)
		if (n <= 2048)
#endif
		{
			if (n <= 128)
			{
				run("Gemm", "Kernel", n, (n <= 64) ? 100 : 30, (n <= 16) ? 50 : ((n <= 64) ? 10 : 1),
					[&]() noexcept
					{
						la::host::kernel::Multiply(C.Data(), A.Data(), B.Data(), C.Rows(), C.Cols(), A.Cols(), C.RowStride(), C.ColStride(), A.RowStride(), A.ColStride(), B.RowStride(), B.ColStride(), 1.0, 0.0);
						perf::DoNotOptimize(C.Data());
					});
			}
			run("Gemm", "Backend", n, (n <= 64) ? 100 : ((n <= 512) ? 30 : ((n <= 2048) ? 10 : 3)), (n <= 16) ? 50 : ((n <= 64) ? 10 : 1),
				[&]() noexcept
				{
					la::host::cblas::Multiply(C, A, B, 1.0, 0.0);
					perf::DoNotOptimize(C.Data());
				});
		}

#if defined(LA_USE_CUDA)
		{
			constexpr auto CudaP = la::MemoryDomain::Device;
			la::ColumnWiseMatrix<double, CudaP> dA(n, n);
			la::ColumnWiseMatrix<double, CudaP> dB(n, n);
			la::ColumnWiseMatrix<double, CudaP> dC(n, n);
			dA.CopyFrom(std::vector<double>(A.Data(), A.Data() + n * n));
			dB.CopyFrom(std::vector<double>(B.Data(), B.Data() + n * n));
			la::Zero(dC);
			run("Gemm", "cuBLAS", n, (n <= 1024) ? 50 : 10, (n <= 256) ? 10 : 1,
					 [&]() noexcept
					 {
						 dA.Multiply(dC, dB, la::MatrixOperation::NoOp, la::MatrixOperation::NoOp, 1.0, 0.0);
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(dC.Data());
					 });
		}
#endif
	}

	// Tridiagonal Level 3
	for (const std::size_t n : benchSizes)
	{
		la::Vector<double, P> lower(n);
		la::Vector<double, P> diag(n);
		la::Vector<double, P> upper(n);
		lower.Fill(-1.0);
		diag.Fill(4.0);
		upper.Fill(-1.0);
		la::TridiagonalMatrix<double, P> T(std::move(lower), std::move(diag), std::move(upper));
		la::ColumnWiseMatrix<double, P> B(n, 4);
		la::ColumnWiseMatrix<double, P> C(n, 4);
		B.Fill(1.0);

		const std::size_t innerTri = (n <= 64) ? 100 : ((n <= 1024) ? 25 : 5);
		run("TridiagMultiply", "Kernel", n, 200, innerTri,
				 [&]() noexcept
				 {
					 la::Multiply(C, T, B);
					 perf::DoNotOptimize(C.Data());
				 });

		la::Vector<double, P> dlWork(n);
		la::Vector<double, P> dWork(n);
		la::Vector<double, P> duWork(n);
		la::Vector<double, P> triScratch(n * simd::LaneCount<double>() * la::host::kernel::detail::optimalTiles);
		run("TridiagSolve", "Kernel", n, 200, innerTri,
				 [&]() noexcept
				 {
					 dlWork.CopyFrom(T.GetLowerDiagonal());
					 dWork.CopyFrom(T.GetDiagonal());
					 duWork.CopyFrom(T.GetUpperDiagonal());
					 C.CopyFrom(B);
					 la::host::kernel::Factor(dlWork.Data(), dWork.Data(), duWork.Data(), n);
					 la::host::kernel::SolveVectorized(C.Data(), triScratch.Data(), dlWork.Data(), dWork.Data(), duWork.Data(), n, 4, 4, n);
					 perf::DoNotOptimize(C.Data());
				 });
#if defined(LA_USE_MKL)
		run("TridiagSolve", "Backend", n, 200, innerTri,
				 [&]() noexcept
				 {
					 dlWork.CopyFrom(T.GetLowerDiagonal());
					 dWork.CopyFrom(T.GetDiagonal());
					 duWork.CopyFrom(T.GetUpperDiagonal());
					 C.CopyFrom(B);
					 const MKL_INT mklN = static_cast<MKL_INT>(n);
					 const MKL_INT mklNrhs = 4;
					 MKL_INT info = 0;
					 ddtsvb(&mklN, &mklNrhs, dlWork.Data() + 1, dWork.Data(), duWork.Data(), C.Data(), &mklN, &info);
					 perf::DoNotOptimize(info);
					 perf::DoNotOptimize(C.Data());
				 });
#elif defined(LA_USE_OPENBLAS) || defined(LA_USE_AOCL)
		run("TridiagSolve", "Backend", n, 200, innerTri,
				 [&]() noexcept
				 {
					 dlWork.CopyFrom(T.GetLowerDiagonal());
					 dWork.CopyFrom(T.GetDiagonal());
					 duWork.CopyFrom(T.GetUpperDiagonal());
					 C.CopyFrom(B);
					 const lapack_int info = LAPACKE_dgtsv(LAPACK_COL_MAJOR, static_cast<lapack_int>(n), 4, dlWork.Data() + 1, dWork.Data(), duWork.Data(), C.Data(),
														   static_cast<lapack_int>(n));
					 perf::DoNotOptimize(info);
					 perf::DoNotOptimize(C.Data());
				 });
#endif

#if defined(LA_USE_CUDA)
		{
			constexpr auto CudaP = la::MemoryDomain::Device;
			la::Vector<double, CudaP> dLower(n);
			la::Vector<double, CudaP> dDiag(n);
			la::Vector<double, CudaP> dUpper(n);
			dLower.CopyFrom(std::vector<double>(n, -1.0));
			dDiag.CopyFrom(std::vector<double>(n, 4.0));
			dUpper.CopyFrom(std::vector<double>(n, -1.0));
			la::TridiagonalMatrix<double, CudaP> dT(std::move(dLower), std::move(dDiag), std::move(dUpper));
			la::ColumnWiseMatrix<double, CudaP> dB(n, 4);
			la::ColumnWiseMatrix<double, CudaP> dC(n, 4);
			dB.Fill(1.0);
			la::Zero(dC);
			std::uintptr_t triWorkPtr = 0x0;
			std::size_t triWorkSize = 0;

			const std::size_t itersTriCu = (n <= 1024) ? 50 : 20;
			const std::size_t innerTriCu = (n <= 512) ? 5 : 1;
			run("TridiagMultiply", "cuBLAS", n, itersTriCu, innerTriCu,
					 [&]() noexcept
					 {
						 auto ok = la::routines::cuda::TridiagonalMultiply(dC.Data(), dC.LeadingDimension(), dT.GetLowerDiagonal().Data(), dT.GetDiagonal().Data(),
																		   dT.GetUpperDiagonal().Data(), dB.Data(), dB.LeadingDimension(), dT.Rows(), dB.Cols(),
																		   la::MatrixOperation::None, 1.0, 0.0);
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(ok);
						 perf::DoNotOptimize(dC.Data());
					 });
			run("TridiagSolve", "cuBLAS", n, itersTriCu, innerTriCu,
					 [&]() noexcept
					 {
						 dC.CopyFrom(dB);
						 auto ok = la::routines::cuda::TridiagonalLuSolve(dC.Data(), dC.Rows(), dC.Cols(), dC.LeadingDimension(), dT.GetLowerDiagonal().Data(),
																		  dT.GetDiagonal().Data(), dT.GetUpperDiagonal().Data(), triWorkPtr, triWorkSize,
																		  la::MatrixOperation::None);
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(ok);
						 perf::DoNotOptimize(dC.Data());
					 });
			if (triWorkPtr != 0x0)
			{
				auto* ptr = reinterpret_cast<double*>(triWorkPtr);
				la::routines::device::Free<CudaP>(ptr);
			}
		}
#endif
	}

#if defined(LA_USE_CUDA)
	// CUDA BlasExtensions baseline
	for (const std::size_t n : benchSizes)
	{
		if (n > 2048)
			continue;
		constexpr auto CudaP = la::MemoryDomain::Device;
		la::ColumnWiseMatrix<double, CudaP> dMat(n, n);
		la::Vector<double, CudaP> dAlpha(n);
		la::Vector<int, CudaP> dArgMin(n);
		la::Vector<double, CudaP> dX(n);
		la::Vector<double, CudaP> dY(n);
		la::Vector<double, CudaP> dZ(n);
		dMat.Fill(2.0);
		dAlpha.Fill(0.5);
		dX.Fill(1.5);
		dY.Fill(2.5);
		la::Zero(dZ);

		const std::size_t itersExt = (n <= 256) ? 30 : 10;
		run("ScaleColumns", "cuBLAS", n, itersExt, 1,
				 [&]() noexcept
				 {
					 auto ok = la::routines::cuda::ScaleColumns(dMat.Data(), dAlpha.Data(), dMat.Rows(), dMat.Cols(), dMat.LeadingDimension());
					 cudaDeviceSynchronize();
					 perf::DoNotOptimize(ok);
					 perf::DoNotOptimize(dMat.Data());
				 });
		run("ColumnWiseArgAbsMin", "cuBLAS", n, itersExt, 1,
				 [&]() noexcept
				 {
					 auto ok = la::routines::cuda::ColumnWiseArgAbsMin(dArgMin.Data(), dMat.Data(), dMat.Rows(), dMat.Cols(), dMat.LeadingDimension());
					 cudaDeviceSynchronize();
					 perf::DoNotOptimize(ok);
					 perf::DoNotOptimize(dArgMin.Data());
				 });
		run("ElementWiseProduct", "cuBLAS", n, 50, (n <= 512) ? 5 : 1,
				 [&]() noexcept
				 {
					 auto ok = la::routines::cuda::HadamardProduct(dZ.Data(), dX.Data(), dY.Data(), dZ.Size(), 1.0);
					 cudaDeviceSynchronize();
					 perf::DoNotOptimize(ok);
					 perf::DoNotOptimize(dZ.Data());
				 });
	}
#endif

	// LAPACK
	for (const std::size_t n : benchSizes)
	{
		if (n > 2048)
			break;
		la::ColumnWiseMatrix<double, P> Aorig(n, n);
		la::ColumnWiseMatrix<double, P> Awork(n, n);
		la::Vector<int, P> piv(n);
		la::Vector<double, P> tau(n);
		for (std::size_t r = 0; r < n; ++r)
			for (std::size_t c = 0; c < n; ++c)
				Aorig(r, c) = (r == c) ? 10.0 : 0.05;

		const std::size_t itersLap = (n <= 32) ? 80 : ((n <= 256) ? 30 : ((n <= 1024) ? 5 : 3));
		const std::size_t innerLap = (n <= 8) ? 20 : ((n <= 32) ? 5 : 1);
		run("PluFactor", "Kernel", n, itersLap, innerLap,
				 [&]() noexcept
				 {
					 Awork.CopyFrom(Aorig);
					 auto ok = la::host::kernel::plu::Factor(Awork.Data(), piv.Data(), Awork.Rows(), Awork.LeadingDimension());
					 perf::DoNotOptimize(ok);
				 });
		run("PluFactor", "Backend", n, itersLap, innerLap,
				 [&]() noexcept
				 {
					 Awork.CopyFrom(Aorig);
#if defined(LA_USE_EIGEN)
					 Eigen::Map<Eigen::MatrixXd> aMap(Awork.Data(), static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
					 Eigen::PartialPivLU<Eigen::Ref<Eigen::MatrixXd>> lu(aMap);
					 perf::DoNotOptimize(lu.rows());
#else
					 auto ok = la::host::lapacke::plu::Factor(Awork, piv);
					 perf::DoNotOptimize(ok);
#endif
				 });

		run("CholeskyFactor", "Kernel", n, itersLap, innerLap,
				 [&]() noexcept
				 {
					 Awork.CopyFrom(Aorig);
					 auto ok = la::host::kernel::chol::Factor(Awork.Data(), Awork.Rows(), Awork.LeadingDimension());
					 perf::DoNotOptimize(ok);
				 });
		run("CholeskyFactor", "Backend", n, itersLap, innerLap,
				 [&]() noexcept
				 {
					 Awork.CopyFrom(Aorig);
#if defined(LA_USE_EIGEN)
					 Eigen::Map<Eigen::MatrixXd> aMap(Awork.Data(), static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
					 Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(aMap);
					 perf::DoNotOptimize(llt.info());
#else
					 auto ok = la::host::lapacke::chol::Factor(Awork);
					 perf::DoNotOptimize(ok);
#endif
				 });

		run("QrFactor", "Kernel", n, itersLap, innerLap,
				 [&]() noexcept
				 {
					 Awork.CopyFrom(Aorig);
					 (void)la::host::kernel::qr::Factor(Awork.Data(), tau.Data(), Awork.Rows(), Awork.LeadingDimension());
					 perf::DoNotOptimize(Awork.Data());
				 });
		run("QrFactor", "Backend", n, itersLap, innerLap,
				 [&]() noexcept
				 {
					 Awork.CopyFrom(Aorig);
#if defined(LA_USE_EIGEN)
					 Eigen::Map<Eigen::MatrixXd> aMap(Awork.Data(), static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
					 Eigen::HouseholderQR<Eigen::Ref<Eigen::MatrixXd>> qr(aMap);
					 perf::DoNotOptimize(qr.rows());
#else
					 auto ok = la::host::lapacke::qr::Factor(Awork, tau);
					 perf::DoNotOptimize(ok);
#endif
				 });

#if defined(LA_USE_CUDA)
		{
			constexpr auto CudaP = la::MemoryDomain::Device;
			la::ColumnWiseMatrix<double, CudaP> dAorig(n, n);
			la::ColumnWiseMatrix<double, CudaP> dAwork(n, n);
			la::Vector<int, CudaP> dPiv(n);
			la::Vector<double, CudaP> dTau(n);
			dAorig.CopyFrom(std::vector<double>(Aorig.Data(), Aorig.Data() + n * n));

			const auto cusolverHandle = la::routines::cuda::detail::CusolverDenseHandle();
			const int cuN = static_cast<int>(n);
			const int cuLda = static_cast<int>(dAwork.LeadingDimension());
			int cholLwork = 0;
			cusolverDnDpotrf_bufferSize(cusolverHandle, CUBLAS_FILL_MODE_LOWER, cuN, dAwork.Data(), cuLda, &cholLwork);
			la::Vector<double, CudaP> dCholWork(static_cast<std::size_t>(std::max(1, cholLwork)));
			la::Vector<int, CudaP> dInfo(1);
			std::uintptr_t qrWorkPtr = 0x0;
			std::size_t qrWorkSize = 0;

			run("PluFactor", "cuBLAS", n, (n <= 256) ? 20 : 5, 1,
					 [&]() noexcept
					 {
						 dAwork.CopyFrom(dAorig);
						 auto ok = la::routines::cuda::LuFactorization(dAwork.Data(), dAwork.Rows(), dAwork.LeadingDimension(), dPiv.Data());
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(ok);
					 });
			run("CholeskyFactor", "cuBLAS", n, (n <= 256) ? 20 : 5, 1,
					 [&]() noexcept
					 {
						 dAwork.CopyFrom(dAorig);
						 const auto st = cusolverDnDpotrf(cusolverHandle, CUBLAS_FILL_MODE_LOWER, cuN, dAwork.Data(), cuLda, dCholWork.Data(), cholLwork, dInfo.Data());
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(st);
					 });
			run("QrFactor", "cuBLAS", n, (n <= 256) ? 20 : 5, 1,
					 [&]() noexcept
					 {
						 dAwork.CopyFrom(dAorig);
						 auto ok = la::routines::cuda::QrFactorization(dAwork.Data(), dAwork.Rows(), dAwork.LeadingDimension(), dTau.Data(), qrWorkPtr, qrWorkSize);
						 cudaDeviceSynchronize();
						 perf::DoNotOptimize(ok);
					 });
			if (qrWorkPtr != 0x0)
			{
				auto* ptr = reinterpret_cast<double*>(qrWorkPtr);
				la::routines::device::Free<CudaP>(ptr);
			}
		}
#endif

		if (n <= 512)
		{
			la::Vector<double, P> sigma(n);
			la::ColumnWiseMatrix<double, P> U(n, n);
			la::ColumnWiseMatrix<double, P> VT(n, n);

			const std::size_t svdIters = (n <= 32) ? 50 : ((n <= 128) ? 10 : 3);
			const std::size_t svdInner = (n <= 8) ? 20 : ((n <= 32) ? 2 : 1);
			run("SvdFactor", "Kernel", n, svdIters, svdInner,
					 [&]() noexcept
					 {
						 Awork.CopyFrom(Aorig);
						 (void)la::host::kernel::svd::Factor(Awork.Data(), sigma.Data(), U.Data(), VT.Data(), Awork.Rows(), Awork.Cols(), Awork.LeadingDimension(), U.LeadingDimension(), VT.LeadingDimension());
						 perf::DoNotOptimize(sigma.Data());
					 });
			run("SvdFactor", "Backend", n, svdIters, svdInner,
					 [&]() noexcept
					 {
						 Awork.CopyFrom(Aorig);
						 auto ok = la::host::lapacke::svd::Factor(Awork, sigma, U, VT);
						 perf::DoNotOptimize(ok);
					 });

#if defined(LA_USE_CUDA)
			{
				constexpr auto CudaP = la::MemoryDomain::Device;
				la::ColumnWiseMatrix<double, CudaP> dAorig(n, n);
				la::ColumnWiseMatrix<double, CudaP> dAwork(n, n);
				la::Vector<double, CudaP> dSigma(n);
				la::ColumnWiseMatrix<double, CudaP> dU(n, n);
				la::ColumnWiseMatrix<double, CudaP> dVT(n, n);
				dAorig.CopyFrom(std::vector<double>(Aorig.Data(), Aorig.Data() + n * n));

				const auto cusolverHandle = la::routines::cuda::detail::CusolverDenseHandle();
				const int cuN = static_cast<int>(n);
				const int cuLda = static_cast<int>(dAwork.LeadingDimension());
				int svdLwork = 0;
				cusolverDnDgesvd_bufferSize(cusolverHandle, cuN, cuN, &svdLwork);
				la::Vector<double, CudaP> dSvdWork(static_cast<std::size_t>(std::max(1, svdLwork)));
				la::Vector<double, CudaP> dRwork(std::max<std::size_t>(1, 5 * n));
				la::Vector<int, CudaP> dInfo(1);

				run("SvdFactor", "cuBLAS", n, (n <= 256) ? 20 : 5, 1,
						 [&]() noexcept
						 {
							 dAwork.CopyFrom(dAorig);
							 const auto st = cusolverDnDgesvd(cusolverHandle, 'S', 'S', cuN, cuN, dAwork.Data(), cuLda, dSigma.Data(), dU.Data(), cuLda, dVT.Data(), cuLda,
															  dSvdWork.Data(), svdLwork, dRwork.Data(), dInfo.Data());
							 cudaDeviceSynchronize();
							 perf::DoNotOptimize(st);
						 });
			}
#endif
		}
	}

	// ------------------------------------------------------------------------
	// Sparse Level 1: SparseAxpy (double & float) vs MKL cblas_{d,s}axpyi
	// ------------------------------------------------------------------------
	{
		constexpr std::array<std::size_t, 7> sparseNnzSizes = { 8, 32, 128, 512, 2048, 8192, 32768 };
		for (const std::size_t nnz : sparseNnzSizes)
		{
			const std::size_t denseSize = nnz * 10;
			const std::size_t iters = (nnz <= 512) ? 200 : ((nnz <= 8192) ? 100 : 50);
			const std::size_t inner = (nnz <= 64) ? 2000 : ((nnz <= 1024) ? 400 : ((nnz <= 8192) ? 50 : 10));

			std::vector<int> idx(nnz);
			std::vector<double> valsD(nnz);
			std::vector<double> zD(denseSize, 1.0);
			std::vector<float> valsF(nnz);
			std::vector<float> zF(denseSize, 1.0F);
			for (std::size_t i = 0; i < nnz; ++i)
			{
				idx[i] = static_cast<int>(i * 10 + ((i * 7) % 9));
				valsD[i] = 1.0 + 0.001 * static_cast<double>(i);
				valsF[i] = 1.0F + 0.001F * static_cast<float>(i);
			}
			const double alphaD = 2.5;
			const float alphaF = 2.5F;

			run("SparseAxpy", "Kernel", nnz, iters, inner,
				[&]() noexcept
				{
					la::host::kernel::SparseAxpy(zD.data(), valsD.data(), idx.data(), nnz, alphaD);
					perf::DoNotOptimize(zD.data());
				});
#if defined(LA_USE_MKL)
			run("SparseAxpy", "Backend", nnz, iters, inner,
				[&]() noexcept
				{
					cblas_daxpyi(static_cast<int>(nnz), alphaD, valsD.data(), idx.data(), zD.data());
					perf::DoNotOptimize(zD.data());
				});
#endif

			run("SparseAxpyF", "Kernel", nnz, iters, inner,
				[&]() noexcept
				{
					la::host::kernel::SparseAxpy(zF.data(), valsF.data(), idx.data(), nnz, alphaF);
					perf::DoNotOptimize(zF.data());
				});
#if defined(LA_USE_MKL)
			run("SparseAxpyF", "Backend", nnz, iters, inner,
				[&]() noexcept
				{
					cblas_saxpyi(static_cast<int>(nnz), alphaF, valsF.data(), idx.data(), zF.data());
					perf::DoNotOptimize(zF.data());
				});
#endif
		}
	}

	// ------------------------------------------------------------------------
	// Sparse Level 2: CsrSpMv (double) vs MKL mkl_sparse_d_mv
	// ------------------------------------------------------------------------
	{
		constexpr std::array<std::size_t, 5> spmvRows = { 64, 256, 1024, 4096, 16384 };
		constexpr std::size_t nnzPerRow = 16;
		for (const std::size_t nRows : spmvRows)
		{
			const std::size_t iters = (nRows <= 1024) ? 100 : 40;
			const std::size_t inner = (nRows <= 256) ? 500 : ((nRows <= 1024) ? 100 : ((nRows <= 4096) ? 20 : 5));

			std::vector<int> rowPtr(nRows + 1, 0);
			std::vector<int> colIdx;
			std::vector<double> vals;
			colIdx.reserve(nRows * nnzPerRow);
			vals.reserve(nRows * nnzPerRow);

			const std::size_t step = std::max(std::size_t { 1 }, nRows / nnzPerRow);
			for (std::size_t r = 0; r < nRows; ++r)
			{
				for (std::size_t k = 0; k < nnzPerRow; ++k)
				{
					const std::size_t c = (r + k * step) % nRows;
					colIdx.push_back(static_cast<int>(c));
					vals.push_back(1.0 + 0.01 * static_cast<double>(k));
				}
				std::sort(colIdx.begin() + static_cast<std::ptrdiff_t>(rowPtr[r]), colIdx.end());
				rowPtr[r + 1] = static_cast<int>(colIdx.size());
			}

			std::vector<double> x(nRows, 1.5);
			std::vector<double> y(nRows, 0.0);

			run("CsrSpMv", "Kernel", nRows, iters, inner,
				[&]() noexcept
				{
					la::host::kernel::CsrSpMv(y.data(), vals.data(), colIdx.data(), rowPtr.data(), nRows, nRows, x.data(), la::MatrixOperation::None, 1.0, 0.0);
					perf::DoNotOptimize(y.data());
				});

#if defined(LA_USE_MKL)
			sparse_matrix_t mklA = nullptr;
			mkl_sparse_d_create_csr(&mklA, SPARSE_INDEX_BASE_ZERO, static_cast<int>(nRows), static_cast<int>(nRows), rowPtr.data(), rowPtr.data() + 1, colIdx.data(), vals.data());
			const matrix_descr descr { SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_FULL, SPARSE_DIAG_NON_UNIT };
			run("CsrSpMv", "Backend", nRows, iters, inner,
				[&]() noexcept
				{
					mkl_sparse_d_mv(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, mklA, descr, x.data(), 0.0, y.data());
					perf::DoNotOptimize(y.data());
				});
			mkl_sparse_destroy(mklA);
#endif
		}
	}

	// ------------------------------------------------------------------------
	// Sparse Solvers: CG & BiCGSTAB vs MKL PARDISO (2D 5-point stencil grid)
	// ------------------------------------------------------------------------
	{
		constexpr std::array<std::size_t, 4> gridSides = { 8, 16, 32, 64 };
		for (const std::size_t side : gridSides)
		{
			const auto n = side * side;
			const std::size_t iters = (n <= 256) ? 50 : ((n <= 1024) ? 20 : 10);
			const std::size_t inner = (n <= 256) ? 10 : ((n <= 1024) ? 3 : 1);

			// Build 2D 5-point Laplacian (SPD: 4 on diag, -1 on 4 neighbors)
			std::vector<la::SparseKeyValueTriple<double>> spdTriples;
			spdTriples.reserve(5 * n);
			for (std::size_t gy = 0; gy < side; ++gy)
			{
				for (std::size_t gx = 0; gx < side; ++gx)
				{
					const std::size_t id = gy * side + gx;
					spdTriples.emplace_back(id, id, 4.0);
					if (gx > 0)
						spdTriples.emplace_back(id, id - 1, -1.0);
					if (gx + 1 < side)
						spdTriples.emplace_back(id, id + 1, -1.0);
					if (gy > 0)
						spdTriples.emplace_back(id, id - side, -1.0);
					if (gy + 1 < side)
						spdTriples.emplace_back(id, id + side, -1.0);
				}
			}

			la::SparseMatrix<double, P> spdA(spdTriples, n, n);
			const auto xTrue = la::LinSpace<double, P>(1.0, 2.0, n);
			const auto bSpd = spdA * xTrue;
			la::Vector<double, P> xWork(n, 0.0);

			la::sparse::CgSolver<double, P> cgPrecomp(spdA, 2 * n, 1e-8);
			la::sparse::BiCgStabSolver<double, P> biCgPrecomp(spdA, 2 * n, 1e-8);

			run("SparseSolver", "CgFactor", n, iters, inner,
				[&]() noexcept
				{
					cgPrecomp.Factor();
					perf::DoNotOptimize(cgPrecomp.IsValid());
				});

			run("SparseSolver", "CgSolveOnly", n, iters, inner,
				[&]() noexcept
				{
					xWork.Fill(0.0);
					const bool ok = cgPrecomp.Solve(xWork, bSpd);
					perf::DoNotOptimize(ok);
				});

			run("SparseSolver", "BiCgStabSolveOnly", n, iters, inner,
				[&]() noexcept
				{
					xWork.Fill(0.0);
					const bool ok = biCgPrecomp.Solve(xWork, bSpd);
					perf::DoNotOptimize(ok);
				});

#if defined(LA_USE_MKL)
			{
				la::PardisoLuSparseSolver<double, P> pardisoPrecomp;
				const bool preOk = pardisoPrecomp.Precompute(spdA);
				perf::DoNotOptimize(preOk);
				la::Matrix<double, P> xMat(n, 1, 0.0);
				const auto bMat = bSpd.AsMatrix();

				run("SparseSolver", "MklPardisoFactor", n, (n <= 256) ? 20 : 5, 1,
					[&]() noexcept
					{
						la::PardisoLuSparseSolver<double, P> solver;
						const bool ok = solver.Precompute(spdA);
						perf::DoNotOptimize(ok);
					});

				run("SparseSolver", "MklPardisoSolveOnly", n, iters, inner,
					[&]() noexcept
					{
						const bool ok = pardisoPrecomp.Solve(xMat, bMat);
						perf::DoNotOptimize(ok);
					});

				run("SparseSolver", "MklPardisoFull", n, (n <= 256) ? 20 : 5, 1,
					[&]() noexcept
					{
						la::PardisoLuSparseSolver<double, P> solver;
						const bool ok = solver.Precompute(spdA) && solver.Solve(xMat, bMat);
						perf::DoNotOptimize(ok);
					});
			}
#endif
		}
	}

	return 0;
}

#if defined(LA_USE_EIGEN) && defined(__GNUC__) && !defined(__clang__)
IGNORE_WARNING_POP()
#endif
