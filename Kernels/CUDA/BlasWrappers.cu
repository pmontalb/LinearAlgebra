
#include "BlasWrappers.h"
#include "DeviceManager.cuh"
#include "DeviceTraits.cuh"

#include "Impl/Assert.h"
#include "Initializer.h"
#include "MemoryManager.h"

#include <array>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cusolverSp.h>
#include <cusparse_v2.h>

namespace la::routines::cuda
{
	static constexpr std::array<cublasOperation_t, 2> cublasOperation = { { CUBLAS_OP_N, CUBLAS_OP_T } };

	namespace kernels
	{
		// z = alpha * x + beta * y + gamma * z
		template<typename T>
		__global__ void NaiveAffineOperator(T* z, const T* x, const T* y, const std::size_t size, const T alpha, const T beta, const T gamma)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			for (auto i = tid; i < size; i += step)
				z[i] = x[i] * alpha + y[i] * beta + z[i] * gamma;
		}

		// z = alpha * x + beta * y + gamma * z
		template<typename T>
		__global__ void NaiveElementWiseProduct(T* __restrict__ z, const T* __restrict__ x, const T* __restrict__ y, const std::size_t size, const T alpha)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			for (auto i = tid; i < size; i += step)
				z[i] = x[i] * y[i] * alpha;
		}

		// y = alpha * T * x + beta * y
		template<typename T>
		__global__ void NaiveDot(T* __restrict__ y, const T* __restrict__ l, const T* __restrict__ d, const T* __restrict__ u, const T* __restrict__ x, const std::size_t size, const T alpha,
								 const T beta)
		{
			const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
			const auto step = gridDim.x * blockDim.x;

			if (tid == 0)
			{
				y[0] = alpha * (d[0] * x[0] + u[0] * x[1]) + beta * y[0];
				y[size - 1] = alpha * (l[size - 1] * x[size - 2] + d[size - 1] * x[size - 1]) + beta * y[size - 1];
			}
			else
			{
				for (auto i = tid; i < size; i += step)
					y[i] = alpha * (l[i] * x[i - 1] + d[i] * x[i] + u[i] * x[i + 1]) + beta * y[i];
			}
		}

		// y = alpha * T * x + beta * y
		template<typename T>
		__global__ void NaiveMultiply(T* __restrict__ y, const T* __restrict__ l, const T* __restrict__ d, const T* __restrict__ u, const T* __restrict__ x, const std::size_t size, const T alpha,
									  const T beta)
		{
			const auto tidX = blockIdx.x * blockDim.x + threadIdx.x;
			const auto stepX = gridDim.x * blockDim.x;

			const auto tidY = blockIdx.y * blockDim.y + threadIdx.y;
			const auto stepY = gridDim.y * blockDim.y;

			for (auto i = tidX; i < size; i += stepX)
			{
				for (auto j = tidY; j < size; j += stepY)
				{
					if (i == 0)
					{
						y[j * size] = alpha * (d[0] * x[j * size] + u[0] * x[1 + j * size]) + beta * y[j * size];
						y[size - 1 + j * size] = alpha * (l[size - 1] * x[size - 2 + j * size] + d[size - 1] * x[size - 1 + j * size]) + beta * y[size - 1 + j * size];
					}
					else
					{
						const auto idx = i + j * size;
						const auto idxMinus = (i - 1) + j * size;
						const auto idxPlus = (i + 1) + j * size;
						y[idx] = alpha * (l[i] * x[idxMinus] + d[i] * x[idx] + u[i] * x[idxPlus]) + beta * y[idx];
					}
				}
			}
		}

		// each thread does one column
		template<typename T>
		__global__ void NaiveThomasAlgorithm(T* __restrict__ out, const T* __restrict__ lowerDiag_, const T* __restrict__ diag_, const T* __restrict__ upperDiag_, const T* __restrict__ rhs,
											 T* __restrict__ workBuffer, const std::size_t nRows, const std::size_t nCols)
		{
			const auto tidX = blockIdx.x * blockDim.x + threadIdx.x;
			const auto stepX = gridDim.x * blockDim.x;

			static constexpr auto one = T(1);

			const auto diagInverse = one / diag_[0];
			workBuffer[0] = upperDiag_[0] * diagInverse;

			for (auto j = tidX; j < nCols; j += stepX)
			{
				out[0 + j * nCols] = rhs[0 + j * nCols] / diagInverse;

				// forward substitution
				for (std::size_t i = 1; i < nRows; ++i)
				{
					const auto m = one / (diag_[i] - lowerDiag_[i] * workBuffer[static_cast<int>(i) - 1]);
					workBuffer[i] = upperDiag_[i] * m;
					out[i + j * nCols] = (rhs[i + j * nCols] - lowerDiag_[i] * out[i - 1 + j * nCols]) * m;
				}

				// backward substitution
				for (std::size_t iIter = nRows - 1; iIter != 0; --iIter)
				{
					const auto i = iIter - 1;
					out[i + j * nCols] -= workBuffer[i] * out[iIter + j * nCols];
				}
			}
		}

	}	 // namespace kernels

	namespace detail
	{
		const cublasHandle_t& CublasHandle()
		{
			static bool hasBeenInitialised = false;
			static cublasHandle_t cublasHandle;
			if (!hasBeenInitialised)
			{
				cublasCreate_v2(&cublasHandle);
				hasBeenInitialised = true;
			}
			return cublasHandle;
		}
		const cusolverDnHandle_t& CusolverDenseHandle()
		{
			static bool hasBeenInitialised = false;
			static cusolverDnHandle_t cusolverDenseHandle;
			if (!hasBeenInitialised)
			{
				cusolverDnCreate(&cusolverDenseHandle);
				hasBeenInitialised = true;
			}
			return cusolverDenseHandle;
		}
		const cusolverSpHandle_t& CusolverSparseHandle()
		{
			static bool hasBeenInitialised = false;
			static cusolverSpHandle_t cusolverSparseHandle;
			if (!hasBeenInitialised)
			{
				cusolverSpCreate(&cusolverSparseHandle);
				hasBeenInitialised = true;
			}
			return cusolverSparseHandle;
		}

		const cusparseHandle_t& CusparseHandle()
		{
			static bool hasBeenInitialised = false;
			static cusparseHandle_t cusparseHandle;
			if (!hasBeenInitialised)
			{
				cusparseCreate(&cusparseHandle);
				hasBeenInitialised = true;
			}
			return cusparseHandle;
		}

		const cusparseMatDescr_t& CsrMatrixDescription()
		{
			static bool hasBeenInitialised = false;
			static cusparseMatDescr_t descr;
			if (!hasBeenInitialised)
			{
				cusparseCreateMatDescr(&descr);
				cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL);
				cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO);
				hasBeenInitialised = true;
			}
			return descr;
		}

	}	 // namespace detail

	template<MathDomain DomainT>
	[[nodiscard]] bool Add(MemoryBuffer<DomainT>& z, const MemoryBuffer<DomainT>& x, const MemoryBuffer<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		if (!Copy(z, y))
			return false;

		const auto& handle = detail::CublasHandle();
		if constexpr (DomainT == MathDomain::Float)
			cublasSaxpy(handle, static_cast<int>(z.size), &alpha, buffer::GetPointer(x), 1, buffer::GetPointer(z), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cublasDaxpy(handle, static_cast<int>(z.size), &alpha, buffer::GetPointer(x), 1, buffer::GetPointer(z), 1);
		else if constexpr (DomainT == MathDomain::Int)
		{
			static constexpr auto traits = device::cuda::DeviceTraits<DomainT> {};
			kernels::NaiveAffineOperator<<<traits.nBlocks, traits.nThreadsPerBlock>>>(z.GetPointer(), x.GetPointer(), x.GetPointer(), z.size, alpha, 0, 0);
		}

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool AddEqual(MemoryBuffer<DomainT>& z, const MemoryBuffer<DomainT>& x, const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		const auto& handle = detail::CublasHandle();
		if constexpr (DomainT == MathDomain::Float)
			cublasSaxpy(handle, static_cast<int>(z.size), &alpha, buffer::GetPointer(x), 1, buffer::GetPointer(z), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cublasDaxpy(handle, static_cast<int>(z.size), &alpha, buffer::GetPointer(x), 1, buffer::GetPointer(z), 1);
		else if constexpr (DomainT == MathDomain::Int)
		{
			static constexpr auto traits = device::cuda::DeviceTraits<DomainT> {};
			kernels::NaiveAffineOperator<<<traits.nBlocks, traits.nThreadsPerBlock>>>(z.GetPointer(), x.GetPointer(), x.GetPointer(), z.size, alpha, 0, 1);
		}

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool AddEqualMatrix(MemoryTile<DomainT>& A, const MemoryTile<DomainT>& B, const MatrixOperation opA, const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha,
									  const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		const auto& handle = detail::CublasHandle();
		if constexpr (DomainT == MathDomain::Float)
			cublasSgeam(handle, cublasOperation[static_cast<unsigned>(opA)], cublasOperation[static_cast<unsigned>(opB)], A.nRows, A.nCols, &alpha, A.GetPointer(), A.leadingDimension, &beta,
						B.GetPointer(), B.leadingDimension, A.GetPointer(), A.leadingDimension);
		else if constexpr (DomainT == MathDomain::Double)
			cublasDgeam(handle, cublasOperation[static_cast<unsigned>(opA)], cublasOperation[static_cast<unsigned>(opB)], A.nRows, A.nCols, &alpha, A.GetPointer(), A.leadingDimension, &beta,
						B.GetPointer(), B.leadingDimension, A.GetPointer(), A.leadingDimension);
		else
			return AddEqual(A, B, alpha);
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Scale(MemoryBuffer<DomainT>& z, const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		const auto& handle = detail::CublasHandle();

		if constexpr (DomainT == MathDomain::Float)
			cublasSscal(handle, static_cast<int>(z.size), &alpha, z.GetPointer(), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cublasDscal(handle, static_cast<int>(z.size), &alpha, z.GetPointer(), 1);
		else
		{
			static constexpr auto traits = device::cuda::DeviceTraits<DomainT> {};
			static constexpr auto zero = typename DomainTraits<DomainT>::Type(0);
			kernels::NaiveAffineOperator<<<traits.nBlocks, traits.nThreadsPerBlock>>>(z.GetPointer(), z.GetPointer(), z.GetPointer(), z.size, zero, zero, alpha);
		}

		return device::cuda::CheckForErrors();
	}


	template<MathDomain DomainT>
	[[nodiscard]] bool ScaleColumns(MemoryTile<DomainT>& z, const MemoryBuffer<DomainT>& alpha) noexcept
	{
		const auto& handle = detail::CublasHandle();
		cublasPointerMode_t originalPointerMode;
		cublasGetPointerMode(handle, &originalPointerMode);
		cublasSetPointerMode(handle, cublasPointerMode_t::CUBLAS_POINTER_MODE_DEVICE);

		for (size_t i = 0; i < z.nCols; ++i)
		{
			if constexpr (DomainT == MathDomain::Float)
				cublasSscal(handle, static_cast<int>(z.nRows), alpha.GetPointer() + i, z.GetPointer() + i * z.nRows, 1);
			else if constexpr (DomainT == MathDomain::Double)
				cublasDscal(handle, static_cast<int>(z.nRows), alpha.GetPointer() + i, z.GetPointer() + i * z.nRows, 1);
			else
			{
				static constexpr auto traits = device::cuda::DeviceTraits<DomainT> {};
				static constexpr auto zero = typename DomainTraits<DomainT>::Type(0);
				kernels::NaiveAffineOperator<<<traits.nBlocks, traits.nThreadsPerBlock>>>(z.GetPointer() + i * z.nRows, z.GetPointer(), z.GetPointer(), z.size, zero, zero, alpha.GetPointer()[i]);
			}
		}

		cublasSetPointerMode(handle, originalPointerMode);
		return device::cuda::CheckForErrors();
	}


	template<MathDomain DomainT>
	[[nodiscard]] bool ElementWiseProduct(MemoryBuffer<DomainT>& z, const MemoryBuffer<DomainT>& x, const MemoryBuffer<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		const auto& handle = detail::CublasHandle();

		static constexpr auto beta = typename DomainTraits<DomainT>::Type(0);
		if constexpr (DomainT == MathDomain::Float)
			cublasSsbmv(handle, CUBLAS_FILL_MODE_UPPER, z.size, 0,	  // Just the diagonal; 0 super-diagonal bands
						&alpha, x.GetPointer(), 1, y.GetPointer(), 1, &beta, z.GetPointer(), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cublasDsbmv(handle, CUBLAS_FILL_MODE_UPPER, z.size, 0,	  // Just the diagonal; 0 super-diagonal bands
						&alpha, x.GetPointer(), 1, y.GetPointer(), 1, &beta, z.GetPointer(), 1);
		else
		{
			static constexpr auto traits = device::cuda::DeviceTraits<DomainT> {};
			kernels::NaiveElementWiseProduct<<<traits.nBlocks, traits.nThreadsPerBlock>>>(z.GetPointer(), x.GetPointer(), y.GetPointer(), z.size, alpha);
		}

		return device::cuda::CheckForErrors();
	}


	template<MathDomain DomainT>
	[[nodiscard]] bool SubMultiply(MemoryTile<DomainT>& A, const MemoryTile<DomainT>& B, const MemoryTile<DomainT>& C, const std::size_t nRowsB, const std::size_t nColsB, const std::size_t nColsC,
								   const MatrixOperation opB, const MatrixOperation opC, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		const auto& handle = detail::CublasHandle();

		if constexpr (DomainT == MathDomain::Float)
			cublasSgemm(handle, cublasOperation[static_cast<unsigned>(opB)], cublasOperation[static_cast<unsigned>(opC)], nRowsB, nColsC, nColsB, &alpha, B.GetPointer(), B.leadingDimension,
						C.GetPointer(), C.leadingDimension, &beta, A.GetPointer(), A.leadingDimension);
		else if constexpr (DomainT == MathDomain::Double)
			cublasDgemm(handle, cublasOperation[static_cast<unsigned>(opB)], cublasOperation[static_cast<unsigned>(opC)], nRowsB, nColsC, nColsB, &alpha, B.GetPointer(), B.leadingDimension,
						C.GetPointer(), C.leadingDimension, &beta, A.GetPointer(), A.leadingDimension);
		else
			StaticAssertFail<DomainT>();

		return device::cuda::CheckForErrors();
	}


	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedMultiply(MemoryCube<DomainT>& A, const MemoryCube<DomainT>& B, const MemoryCube<DomainT>& C, const std::size_t strideB, const std::size_t strideC,
									   const MatrixOperation opB, const MatrixOperation opC, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		const auto& handle = detail::CublasHandle();

		if constexpr (DomainT == MathDomain::Float)
			cublasSgemmStridedBatched(handle, cublasOperation[static_cast<unsigned>(opB)], cublasOperation[static_cast<unsigned>(opC)], A.nRows, A.nCols, B.nCols, &alpha, B.GetPointer(),
									  B.leadingDimension, strideB, C.GetPointer(), C.leadingDimension, strideC, &beta, A.GetPointer(), A.leadingDimension, A.nRows * A.nCols, A.nCubes);
		else if constexpr (DomainT == MathDomain::Double)
			cublasDgemmStridedBatched(handle, cublasOperation[static_cast<unsigned>(opB)], cublasOperation[static_cast<unsigned>(opC)], A.nRows, A.nCols, B.nCols, &alpha, B.GetPointer(),
									  B.leadingDimension, strideB, C.GetPointer(), C.leadingDimension, strideC, &beta, A.GetPointer(), A.leadingDimension, A.nRows * A.nCols, A.nCubes);
		else
			StaticAssertFail<DomainT>();

		return device::cuda::CheckForErrors();
	}


	template<MathDomain DomainT>
	[[nodiscard]] bool Dot(MemoryBuffer<DomainT>& y, const MemoryTile<DomainT>& A, const MemoryBuffer<DomainT>& x, const MatrixOperation opA, const typename DomainTraits<DomainT>::Type alpha,
						   const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		const auto& handle = detail::CublasHandle();

		if constexpr (DomainT == MathDomain::Float)
			cublasSgemv(handle, cublasOperation[static_cast<unsigned>(opA)], A.nRows, A.nCols, &alpha, A.GetPointer(), A.leadingDimension, x.GetPointer(), 1, &beta, y.GetPointer(), 1);
		else if constexpr (DomainT == MathDomain::Double)
			cublasDgemv(handle, cublasOperation[static_cast<unsigned>(opA)], A.nRows, A.nCols, &alpha, A.GetPointer(), A.leadingDimension, x.GetPointer(), 1, &beta, y.GetPointer(), 1);
		else
			StaticAssertFail<DomainT>();

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedDot(MemoryTile<DomainT>& A, const MemoryCube<DomainT>& B, const MemoryTile<DomainT>& C, const std::size_t strideB, const std::size_t strideC, const MatrixOperation opB,
								  const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		const auto& handle = detail::CublasHandle();

		if constexpr (DomainT == MathDomain::Float)
			cublasSgemvStridedBatched(handle, cublasOperation[static_cast<unsigned>(opB)], B.nRows, B.nCols, &alpha, B.GetPointer(), B.leadingDimension, strideB, C.GetPointer(), 1, strideC, &beta,
									  A.GetPointer(), 1, A.nRows, B.nCubes);
		else if constexpr (DomainT == MathDomain::Double)
			cublasDgemvStridedBatched(handle, cublasOperation[static_cast<unsigned>(opB)], B.nRows, B.nCols, &alpha, B.GetPointer(), B.leadingDimension, strideB, C.GetPointer(), 1, strideC, &beta,
									  A.GetPointer(), 1, A.nRows, B.nCubes);
		else
			StaticAssertFail<DomainT>();

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool KroneckerProduct(MemoryTile<DomainT>& A, const MemoryBuffer<DomainT>& x, const MemoryBuffer<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		const auto& handle = detail::CublasHandle();

		if constexpr (DomainT == MathDomain::Float)
			cublasSger(handle, x.size, y.size, &alpha, x.GetPointer(), 1, y.GetPointer(), 1, A.GetPointer(), A.nRows);
		else if constexpr (DomainT == MathDomain::Double)
			cublasDger(handle, x.size, y.size, &alpha, x.GetPointer(), 1, y.GetPointer(), 1, A.GetPointer(), A.nRows);
		else
			StaticAssertFail<DomainT>();

		return device::cuda::CheckForErrors();
	}


	template<MathDomain DomainT>
	[[nodiscard]] bool ArgAbsMin(int& argMin, const MemoryBuffer<DomainT>& x) noexcept
	{
		const auto& handle = detail::CublasHandle();

		if constexpr (DomainT == MathDomain::Float)
			cublasIsamin(handle, x.size, x.GetPointer(), 1, &argMin);
		else if constexpr (DomainT == MathDomain::Double)
			cublasIdamin(handle, x.size, x.GetPointer(), 1, &argMin);
		else
			StaticAssertFail<DomainT>();

		// cublasI<t>amin uses 1-indexed array
		--argMin;
		return device::cuda::CheckForErrors();
	}


	template<MathDomain DomainT>
	[[nodiscard]] bool ColumnWiseArgAbsMin(buffer::MemoryBuffer<Provider::cuBlas, MathDomain::Int>& argMin, const MemoryTile<DomainT>& A) noexcept
	{
		const auto& handle = detail::CublasHandle();

		cublasPointerMode_t originalPointerMode;
		cublasGetPointerMode(handle, &originalPointerMode);
		cublasSetPointerMode(handle, cublasPointerMode_t::CUBLAS_POINTER_MODE_DEVICE);

		for (size_t j = 0; j < A.nCols; ++j)
		{
			if constexpr (DomainT == MathDomain::Float)
				cublasIsamin(handle, static_cast<int>(A.nRows), A.GetPointer() + j * A.nRows, 1, argMin.GetPointer() + j);
			else if constexpr (DomainT == MathDomain::Double)
				cublasIdamin(handle, static_cast<int>(A.nRows), A.GetPointer() + j * A.nRows, 1, argMin.GetPointer() + j);
			else
				StaticAssertFail<DomainT>();
		}

		cublasSetPointerMode(handle, originalPointerMode);
		return device::cuda::CheckForErrors();
	}


	template<MathDomain DomainT>
	[[nodiscard]] bool ArgAbsMax(int& argMax, const MemoryBuffer<DomainT>& x) noexcept
	{
		const auto& handle = detail::CublasHandle();

		if constexpr (DomainT == MathDomain::Float)
			cublasIsamax(handle, x.size, x.GetPointer(), 1, &argMax);
		else if constexpr (DomainT == MathDomain::Double)
			cublasIdamax(handle, x.size, x.GetPointer(), 1, &argMax);
		else
			StaticAssertFail<DomainT>();

		// cublasI<t>amax uses 1-indexed array
		--argMax;
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool ColumnWiseArgAbsMax(buffer::MemoryBuffer<Provider::cuBlas, MathDomain::Int>& argMax, const MemoryTile<DomainT>& A) noexcept
	{
		const auto& handle = detail::CublasHandle();

		cublasPointerMode_t originalPointerMode;
		cublasGetPointerMode(handle, &originalPointerMode);
		cublasSetPointerMode(handle, cublasPointerMode_t::CUBLAS_POINTER_MODE_DEVICE);

		for (size_t j = 0; j < A.nCols; ++j)
		{
			if constexpr (DomainT == MathDomain::Float)
				cublasIsamax(handle, static_cast<int>(A.nRows), A.GetPointer() + j * A.nRows, 1, argMax.GetPointer() + j);
			else if constexpr (DomainT == MathDomain::Double)
				cublasIdamax(handle, static_cast<int>(A.nRows), A.GetPointer() + j * A.nRows, 1, argMax.GetPointer() + j);
			else
				StaticAssertFail<DomainT>();
		}

		cublasSetPointerMode(handle, originalPointerMode);
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool EuclideanNorm(typename DomainTraits<DomainT>::Type& norm, const MemoryBuffer<DomainT>& x) noexcept
	{
		const auto& handle = detail::CublasHandle();

		if constexpr (DomainT == MathDomain::Float)
			cublasSnrm2(handle, x.size, x.GetPointer(), 1, &norm);
		else if constexpr (DomainT == MathDomain::Double)
			cublasDnrm2(handle, x.size, x.GetPointer(), 1, &norm);
		else
			StaticAssertFail<DomainT>();

		return device::cuda::CheckForErrors();
	}

	// Dense Solvers
	template<MathDomain DomainT>
	[[nodiscard]] bool LuFactorization(MemoryTile<DomainT>& A, MemoryBuffer<MathDomain::Int>& pivot) noexcept
	{
		const auto& handle = detail::CusolverDenseHandle();

		int* info = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess)
			return false;

		int bufferSize = 0;
		if constexpr (DomainT == MathDomain::Float)
		{
			if (cusolverDnSgetrf_bufferSize(handle, A.nRows, A.nRows, A.GetPointer(), A.leadingDimension, &bufferSize) != CUSOLVER_STATUS_SUCCESS)
				return false;

			MemoryBuffer<DomainT> workBuffer { 0x0, static_cast<std::size_t>(bufferSize) };
			if (!Alloc(workBuffer))
				return false;

			if (cusolverDnSgetrf(handle, A.nRows, A.nRows, A.GetPointer(), A.leadingDimension, workBuffer.GetPointer(), pivot.GetPointer(), info) != CUSOLVER_STATUS_SUCCESS)
				return false;

			if (!Free(workBuffer))
				return false;
		}
		else if constexpr (DomainT == MathDomain::Double)
		{
			if (cusolverDnDgetrf_bufferSize(handle, A.nRows, A.nRows, A.GetPointer(), A.leadingDimension, &bufferSize) != CUSOLVER_STATUS_SUCCESS)
				return false;

			MemoryBuffer<DomainT> workBuffer { 0x0, static_cast<std::size_t>(bufferSize) };
			if (!Alloc(workBuffer))
				return false;

			if (cusolverDnDgetrf(handle, A.nRows, A.nRows, A.GetPointer(), A.leadingDimension, workBuffer.GetPointer(), pivot.GetPointer(), info) != CUSOLVER_STATUS_SUCCESS)
				return false;

			if (!Free(workBuffer))
				return false;
		}
		else
			StaticAssertFail<DomainT>();

		cudaFree(info);
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool LuSolve(const MemoryTile<DomainT>& luFactorization, MemoryTile<DomainT>& rhs, const MemoryBuffer<MathDomain::Int>& pivot, const MatrixOperation opA) noexcept
	{
		const auto& handle = detail::CusolverDenseHandle();

		int* info = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess)
			return false;

		if constexpr (DomainT == MathDomain::Float)
		{
			if (cusolverDnSgetrs(handle, cublasOperation[static_cast<unsigned>(opA)], luFactorization.nRows, rhs.nCols, luFactorization.GetPointer(), luFactorization.leadingDimension,
								 pivot.GetPointer(), rhs.GetPointer(), rhs.leadingDimension, info) != CUSOLVER_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (DomainT == MathDomain::Double)
		{
			if (cusolverDnDgetrs(handle, cublasOperation[static_cast<unsigned>(opA)], luFactorization.nRows, rhs.nCols, luFactorization.GetPointer(), luFactorization.leadingDimension,
								 pivot.GetPointer(), rhs.GetPointer(), rhs.leadingDimension, info) != CUSOLVER_STATUS_SUCCESS)
				return false;
		}
		else
			StaticAssertFail<DomainT>();

		cudaFree(info);
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool QrFactorization(MemoryTile<DomainT>& A, MemoryBuffer<DomainT>& tau, MemoryBuffer<DomainT>& workBuffer) noexcept
	{
		const auto& handle = detail::CusolverDenseHandle();

		int* info = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess)
			return false;

		int bufferSize = 0;
		if constexpr (DomainT == MathDomain::Float)
		{
			if (cusolverDnSgeqrf_bufferSize(handle, A.nRows, A.nRows, A.GetPointer(), A.leadingDimension, &bufferSize) != CUSOLVER_STATUS_SUCCESS)
				return false;

			if (workBuffer.size != static_cast<std::size_t>(bufferSize))
			{
				workBuffer = { 0x0, static_cast<std::size_t>(bufferSize) };
				if (!Alloc(workBuffer))
					return false;
			}

			if (cusolverDnSgeqrf(handle, A.nRows, A.nRows, A.GetPointer(), A.leadingDimension, tau.GetPointer(), workBuffer.GetPointer(), bufferSize, info) != CUSOLVER_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (DomainT == MathDomain::Double)
		{
			if (cusolverDnDgeqrf_bufferSize(handle, A.nRows, A.nRows, A.GetPointer(), A.leadingDimension, &bufferSize) != CUSOLVER_STATUS_SUCCESS)
				return false;

			if (workBuffer.size != static_cast<std::size_t>(bufferSize))
			{
				workBuffer = { 0x0, static_cast<std::size_t>(bufferSize) };
				if (!Alloc(workBuffer))
					return false;
			}

			if (cusolverDnDgeqrf(handle, A.nRows, A.nRows, A.GetPointer(), A.leadingDimension, tau.GetPointer(), workBuffer.GetPointer(), bufferSize, info) != CUSOLVER_STATUS_SUCCESS)
				return false;
		}
		else
			StaticAssertFail<DomainT>();

		cudaFree(info);

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool QrSolve(const MemoryTile<DomainT>& qrFactorization, MemoryTile<DomainT>& rhs, const MemoryBuffer<DomainT>& tau, MemoryBuffer<DomainT>& workBuffer,
							   const MatrixOperation opA) noexcept
	{
		const auto& cublasHandle = detail::CublasHandle();
		const auto& solverHandle = detail::CusolverDenseHandle();

		int* info = nullptr;
		if (cudaMalloc(&info, sizeof(int)) != cudaSuccess)
			return false;
		if (cudaMemset(info, 0, sizeof(int)) != cudaSuccess)
			return false;

		static constexpr auto one = typename DomainTraits<DomainT>::Type(1);

		if constexpr (DomainT == MathDomain::Float)
		{
			if (cusolverDnSormqr(solverHandle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, qrFactorization.nRows, rhs.nCols, qrFactorization.nRows, qrFactorization.GetPointer(), qrFactorization.leadingDimension,
								 tau.GetPointer(), rhs.GetPointer(), rhs.leadingDimension, workBuffer.GetPointer(), workBuffer.size, info) != CUSOLVER_STATUS_SUCCESS)
				return false;

			if (cublasStrsm(cublasHandle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, cublasOperation[static_cast<unsigned>(opA)], CUBLAS_DIAG_NON_UNIT, qrFactorization.nRows, rhs.nCols, &one,
							qrFactorization.GetPointer(), qrFactorization.leadingDimension, rhs.GetPointer(), rhs.leadingDimension) != CUBLAS_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (DomainT == MathDomain::Double)
		{
			if (cusolverDnDormqr(solverHandle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, qrFactorization.nRows, rhs.nCols, qrFactorization.nRows, qrFactorization.GetPointer(), qrFactorization.leadingDimension,
								 tau.GetPointer(), rhs.GetPointer(), rhs.leadingDimension, workBuffer.GetPointer(), workBuffer.size, info) != CUSOLVER_STATUS_SUCCESS)
				return false;

			if (cublasDtrsm(cublasHandle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, cublasOperation[static_cast<unsigned>(opA)], CUBLAS_DIAG_NON_UNIT, qrFactorization.nRows, rhs.nCols, &one,
							qrFactorization.GetPointer(), qrFactorization.leadingDimension, rhs.GetPointer(), rhs.leadingDimension) != CUBLAS_STATUS_SUCCESS)
				return false;
		}
		else
			StaticAssertFail<DomainT>();

		cudaFree(info);

		return device::cuda::CheckForErrors();
	}

	namespace detail
	{
		template<MathDomain DomainT>
		struct CuSparseTraits;

		template<>
		struct CuSparseTraits<MathDomain::Int>
		{
			static constexpr auto Type = cudaDataType_t::CUDA_R_32I;
		};

		template<>
		struct CuSparseTraits<MathDomain::Float>
		{
			static constexpr auto Type = cudaDataType_t::CUDA_R_32F;
		};

		template<>
		struct CuSparseTraits<MathDomain::Double>
		{
			static constexpr auto Type = cudaDataType_t::CUDA_R_64F;
		};
	}	 // namespace detail

	// Sparse Blas
	template<MathDomain DomainT>
	[[nodiscard]] bool AllocateCsrHandle(SparseMemoryTile<DomainT>& A) noexcept
	{
		cusparseSpMatDescr_t sparseA;
		if (cusparseCreateCsr(&sparseA, A.nRows, A.nCols, A.size, A.GetNonZeroRowsPointer(), A.GetNonZeroColumnIndicesPointer(), A.GetPointer(), cusparseIndexType_t::CUSPARSE_INDEX_32I,
							  cusparseIndexType_t::CUSPARSE_INDEX_32I, cusparseIndexBase_t::CUSPARSE_INDEX_BASE_ZERO,
							  detail::CuSparseTraits<DomainT>::Type) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		A.thirdPartyHandle = reinterpret_cast<std::uintptr_t>(sparseA);
		return device::cuda::CheckForErrors();
	}
	template<MathDomain DomainT>
	[[nodiscard]] bool FreeCsrHandle(SparseMemoryTile<DomainT>& A) noexcept
	{
		if (cusparseDestroySpMat(reinterpret_cast<cusparseSpMatDescr_t>(A.thirdPartyHandle)) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool SparseAddEqual(MemoryBuffer<DomainT>& z, const SparseMemoryBuffer<DomainT>& x, const typename DomainTraits<DomainT>::Type alpha) noexcept
	{
		const auto& cuSparseHandle = detail::CusparseHandle();

		// NOLINTNEXTLINE
		auto _x = const_cast<SparseMemoryBuffer<DomainT>&>(x);
		cusparseSpVecDescr_t xDescr;
		cusparseCreateSpVec(&xDescr, z.size, x.size, _x.GetIndexPointer(), _x.GetPointer(), cusparseIndexType_t ::CUSPARSE_INDEX_32I, cusparseIndexBase_t::CUSPARSE_INDEX_BASE_ZERO,
							detail::CuSparseTraits<DomainT>::Type);

		cusparseDnVecDescr_t zDescr;
		cusparseCreateDnVec(&zDescr, z.size, z.GetPointer(), detail::CuSparseTraits<DomainT>::Type);

		static constexpr auto beta = typename DomainTraits<DomainT>::Type(1);
		if (cusparseAxpby(cuSparseHandle, &alpha, xDescr, &beta, zDescr) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		cusparseDestroySpVec(xDescr);
		cusparseDestroyDnVec(zDescr);

		// axpy is asynch!
		device::cuda::Synchronize();
		return device::cuda::CheckForErrors();
	}

	static constexpr std::array<cusparseOperation_t, 2> cusparseOperation { cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE, cusparseOperation_t::CUSPARSE_OPERATION_TRANSPOSE };

	template<MathDomain DomainT>
	[[nodiscard]] bool SparseDot(MemoryBuffer<DomainT>& y, const SparseMemoryTile<DomainT>& A, const MemoryBuffer<DomainT>& x, MemoryBuffer<DomainT>& workBuffer, const MatrixOperation opA,
								 const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		const auto& cuSparseHandle = detail::CusparseHandle();

		// NOLINTNEXTLINE
		auto _x = const_cast<MemoryBuffer<DomainT>&>(x);
		cusparseDnVecDescr_t xDescr;
		cusparseCreateDnVec(&xDescr, x.size, _x.GetPointer(), detail::CuSparseTraits<DomainT>::Type);

		cusparseDnVecDescr_t yDescr;
		cusparseCreateDnVec(&yDescr, y.size, y.GetPointer(), detail::CuSparseTraits<DomainT>::Type);

		if (workBuffer.size == 0)
		{
			cusparseSpMV_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opA)], &alpha, reinterpret_cast<cusparseSpMatDescr_t>(A.thirdPartyHandle), xDescr, &beta, yDescr,
									detail::CuSparseTraits<DomainT>::Type, cusparseSpMVAlg_t::CUSPARSE_SPMV_CSR_ALG1, &workBuffer.size);
			if (!Alloc(workBuffer))
				return false;
		}
		else
		{
#ifndef NDEBUG
			std::size_t bufferSize;
			cusparseSpMV_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opA)], &alpha, reinterpret_cast<cusparseSpMatDescr_t>(A.thirdPartyHandle), xDescr, &beta, yDescr,
									detail::CuSparseTraits<DomainT>::Type, cusparseSpMVAlg_t::CUSPARSE_SPMV_CSR_ALG1, &bufferSize);
			assert(bufferSize == workBuffer.size);
#endif
		}

		if (cusparseSpMV(cuSparseHandle, cusparseOperation[static_cast<int>(opA)], &alpha, reinterpret_cast<cusparseSpMatDescr_t>(A.thirdPartyHandle), xDescr, &beta, yDescr,
						 detail::CuSparseTraits<DomainT>::Type, cusparseSpMVAlg_t::CUSPARSE_SPMV_CSR_ALG1, workBuffer.GetPointer()) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		cusparseDestroyDnVec(xDescr);
		cusparseDestroyDnVec(yDescr);

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedSparseDot(MemoryTile<DomainT>& y, const SparseMemoryCube<DomainT>& A, const MemoryTile<DomainT>& x, const std::size_t strideRowsA, const std::size_t strideValuesA,
										const std::size_t strideX, const MatrixOperation opA, const typename DomainTraits<DomainT>::Type alpha,
										const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		static constexpr auto nStreams = 32;
		cudaStream_t streams[nStreams];

		// create streams
		for (std::size_t i = 0; i < nStreams; i++)
		{
			if (cudaStreamCreate(&streams[i]) != cudaError_t::cudaSuccess)
				return false;
		}

		const auto nCubesPerStream = (A.nCubes + nStreams) / nStreams;

		const auto& cusparseHandle = detail::CusparseHandle();

		// allocate the buffer, as the dimensions of all quantities are the same
		MemoryBuffer<DomainT> workBuffer { 0x0, 0 };
		{
			auto _y = buffer::ExtractColumnBufferFromMatrix(y, 0);
			auto _x = buffer::ExtractColumnBufferFromMatrix(x, 0);
			cusparseDnVecDescr_t xDescr;
			cusparseCreateDnVec(&xDescr, _x.size, _x.GetPointer(), detail::CuSparseTraits<DomainT>::Type);

			cusparseDnVecDescr_t yDescr;
			cusparseCreateDnVec(&yDescr, _y.size, _y.GetPointer(), detail::CuSparseTraits<DomainT>::Type);

			auto _a = buffer::ExtractSparseMatrixBufferFromCube(A, 0);
			if (!AllocateCsrHandle(_a))
				return false;
			cusparseSpMV_bufferSize(cusparseHandle, cusparseOperation[static_cast<int>(opA)], &alpha, reinterpret_cast<cusparseSpMatDescr_t>(_a.thirdPartyHandle), xDescr, &beta, yDescr,
									detail::CuSparseTraits<DomainT>::Type, cusparseSpMVAlg_t::CUSPARSE_SPMV_CSR_ALG1, &workBuffer.size);
			if (!Alloc(workBuffer))
				return false;
			if (!FreeCsrHandle(_a))
				return false;
		}

		std::size_t cubeStart = 0;
		std::size_t cubeEnd = nCubesPerStream;

		for (std::size_t i = 0; i < nStreams; i++)
		{
			if (cusparseSetStream(cusparseHandle, streams[i]) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;
			for (std::size_t j = cubeStart; j < cubeEnd; ++j)
			{
				auto _y = buffer::ExtractColumnBufferFromMatrix(y, j);
				const auto _x = buffer::ExtractColumnBufferFromMatrix(x, strideX > 0 ? j : 0);
				auto _a = buffer::ExtractSparseMatrixBufferFromCube(A, strideValuesA > 0 ? j : 0);
				if (!AllocateCsrHandle(_a))
					return false;
				if (!SparseDot(_y, _a, _x, workBuffer, opA, alpha, beta))
					return false;
				if (!FreeCsrHandle(_a))
					return false;
			}

			cubeStart = cubeEnd;
			cubeEnd = std::min(cubeEnd + nCubesPerStream, A.nCubes);

			if (cubeStart == A.nCubes)
				break;
		}

		if (!Free(workBuffer))
			return false;

		// destroy streams
		for (std::size_t i = 0; i < nStreams; i++)
		{
			if (cudaStreamDestroy(streams[i]) != cudaError_t::cudaSuccess)
				return false;
		}

		// reset stream
		if (cusparseSetStream(cusparseHandle, nullptr) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		device::cuda::Synchronize();
		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool SparseMultiply(MemoryTile<DomainT>& A, const SparseMemoryTile<DomainT>& B, const MemoryTile<DomainT>& C, MemoryBuffer<DomainT>& workBuffer, const bool preprocess,
									  const MatrixOperation opB, const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		const auto& cuSparseHandle = detail::CusparseHandle();

		cusparseDnMatDescr_t aDescr;
		cusparseCreateDnMat(&aDescr, A.nRows, A.nCols, A.leadingDimension, A.GetPointer(), detail::CuSparseTraits<DomainT>::Type, cusparseOrder_t::CUSPARSE_ORDER_COL);

		// NOLINTNEXTLINE
		auto _C = const_cast<MemoryTile<DomainT>&>(C);
		cusparseDnMatDescr_t cDescr;
		cusparseCreateDnMat(&cDescr, C.nRows, C.nCols, C.leadingDimension, _C.GetPointer(), detail::CuSparseTraits<DomainT>::Type, cusparseOrder_t::CUSPARSE_ORDER_COL);

		static constexpr auto noTranspose = cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE;
		static constexpr auto multAlgo = cusparseSpMMAlg_t::CUSPARSE_SPMM_CSR_ALG1;

		if (workBuffer.size == 0)
		{
			cusparseSpMM_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(B.thirdPartyHandle), cDescr, &beta, aDescr,
									detail::CuSparseTraits<DomainT>::Type, multAlgo, &workBuffer.size);
			if (!Alloc(workBuffer))
				return false;
		}

#ifndef NDEBUG
		std::size_t bufferSize;
		cusparseSpMM_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(B.thirdPartyHandle), cDescr, &beta, aDescr,
								detail::CuSparseTraits<DomainT>::Type, multAlgo, &bufferSize);
		assert(bufferSize == workBuffer.size);
#endif

		if (preprocess)
		{
			cusparseSpMM_preprocess(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(B.thirdPartyHandle), cDescr, &beta, aDescr,
									detail::CuSparseTraits<DomainT>::Type, multAlgo, workBuffer.GetPointer());
		}

		if (cusparseSpMM(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(B.thirdPartyHandle), cDescr, &beta, aDescr,
						 detail::CuSparseTraits<DomainT>::Type, multAlgo, workBuffer.GetPointer()) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		cusparseDestroyDnMat(aDescr);
		cusparseDestroyDnMat(cDescr);

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedSparseMultiply(MemoryCube<DomainT>& A, const SparseMemoryCube<DomainT>& B, const MemoryCube<DomainT>& C, MemoryBuffer<DomainT>& workBuffer, const bool preprocess,
											 const std::size_t strideRowsB, const std::size_t strideValuesB, const std::size_t strideC, const MatrixOperation opB,
											 const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta) noexcept
	{
		const auto& cuSparseHandle = detail::CusparseHandle();

		cusparseDnMatDescr_t aDescr;
		cusparseCreateDnMat(&aDescr, A.nRows, A.nCols, A.leadingDimension, A.GetPointer(), detail::CuSparseTraits<DomainT>::Type, cusparseOrder_t::CUSPARSE_ORDER_COL);
		cusparseDnMatSetStridedBatch(aDescr, A.nCubes, A.nRows * A.nCols);

		// NOLINTNEXTLINE
		auto _C = const_cast<MemoryCube<DomainT>&>(C);
		cusparseDnMatDescr_t cDescr;
		cusparseCreateDnMat(&cDescr, C.nRows, C.nCols, C.leadingDimension, _C.GetPointer(), detail::CuSparseTraits<DomainT>::Type, cusparseOrder_t::CUSPARSE_ORDER_COL);
		cusparseDnMatSetStridedBatch(cDescr, C.nCubes, strideC);

		static constexpr auto noTranspose = cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE;
		static constexpr auto multAlgo = cusparseSpMMAlg_t::CUSPARSE_SPMM_CSR_ALG1;

		cusparseCsrSetStridedBatch(reinterpret_cast<cusparseSpMatDescr_t>(B.thirdPartyHandle), B.nCubes, strideRowsB, strideValuesB);

		if (workBuffer.size == 0)
		{
			cusparseSpMM_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(B.thirdPartyHandle), cDescr, &beta, aDescr,
									detail::CuSparseTraits<DomainT>::Type, multAlgo, &workBuffer.size);
			if (!Alloc(workBuffer))
				return false;
		}

#ifndef NDEBUG
		std::size_t bufferSize;
		cusparseSpMM_bufferSize(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(B.thirdPartyHandle), cDescr, &beta, aDescr,
								detail::CuSparseTraits<DomainT>::Type, multAlgo, &bufferSize);
		assert(bufferSize == workBuffer.size);
#endif

		if (preprocess)
		{
			cusparseSpMM_preprocess(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(B.thirdPartyHandle), cDescr, &beta, aDescr,
									detail::CuSparseTraits<DomainT>::Type, multAlgo, workBuffer.GetPointer());
		}

		if (cusparseSpMM(cuSparseHandle, cusparseOperation[static_cast<int>(opB)], noTranspose, &alpha, reinterpret_cast<cusparseSpMatDescr_t>(B.thirdPartyHandle), cDescr, &beta, aDescr,
						 detail::CuSparseTraits<DomainT>::Type, multAlgo, workBuffer.GetPointer()) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
			return false;

		cusparseDestroyDnMat(aDescr);
		cusparseDestroyDnMat(cDescr);

		return device::cuda::CheckForErrors();
	}

	// cusolver sparse
	template<MathDomain DomainT>
	[[nodiscard]] bool SparseQrSolve(const SparseMemoryTile<DomainT>& A, const MemoryTile<DomainT>& b, MemoryTile<DomainT>& x)
	{
		const auto& handle = detail::CusolverSparseHandle();
		const auto& description = detail::CsrMatrixDescription();
		static constexpr auto metisReordering = 3;
		int singularity = 0;
		for (std::size_t j = 0; j < b.nRows; ++j)
		{
			if constexpr (DomainT == MathDomain::Float)
			{
				static constexpr auto tolerance = 1e-7f;
				if (cusolverSpScsrlsvqr(handle, A.nRows, A.size, description, A.GetPointer(), A.GetNonZeroRowsPointer(), A.GetNonZeroColumnIndicesPointer(), b.GetPointer() + j * b.nRows, tolerance,
										metisReordering, x.GetPointer() + j * b.nRows, &singularity) != cusolverStatus_t::CUSOLVER_STATUS_SUCCESS)
					return false;
			}
			else
			{
				static constexpr auto tolerance = 1e-15;
				if (cusolverSpDcsrlsvqr(handle, A.nRows, A.size, description, A.GetPointer(), A.GetNonZeroRowsPointer(), A.GetNonZeroColumnIndicesPointer(), b.GetPointer() + j * b.nRows, tolerance,
										metisReordering, x.GetPointer() + j * b.nRows, &singularity) != cusolverStatus_t::CUSOLVER_STATUS_SUCCESS)
					return false;
			}
		}

		return device::cuda::CheckForErrors();
	}

	// Tridiagonal BLAS
	template<MathDomain DomainT>
	[[nodiscard]] bool Dot(MemoryBuffer<DomainT>& y, const TridiagonalMemoryBuffer<DomainT>& T, const MemoryBuffer<DomainT>& x, const MatrixOperation opA,
						   const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta)
	{
		static_assert(OnDevice<ProviderT>());

		static constexpr auto traits = device::cuda::DeviceTraits<DomainT> {};
		if (opA == MatrixOperation::None)
			kernels::NaiveDot<<<traits.nBlocks, traits.nThreadsPerBlock>>>(y.GetPointer(), T.lowerDiagonal.GetPointer(), T.diagonal.GetPointer(), T.upperDiagonal.GetPointer(), x.GetPointer(), x.size,
																		   alpha, beta);
		else
			kernels::NaiveDot<<<traits.nBlocks, traits.nThreadsPerBlock>>>(y.GetPointer(), T.upperDiagonal.GetPointer() - 1, T.diagonal.GetPointer(), T.lowerDiagonal.GetPointer() + 1, x.GetPointer(),
																		   x.size, alpha, beta);

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Multiply(MemoryTile<DomainT>& A, const TridiagonalMemoryBuffer<DomainT>& T, const MemoryTile<DomainT>& C, const MatrixOperation opA,
								const typename DomainTraits<DomainT>::Type alpha, const typename DomainTraits<DomainT>::Type beta)
	{
		static_assert(OnDevice<ProviderT>());

		static constexpr dim3 blockDim(32, 32);
		const dim3 gridDim((A.nRows + blockDim.x - 1) / blockDim.x, (A.nCols + blockDim.y - 1) / blockDim.y);

		if (opA == MatrixOperation::None)
			kernels::NaiveMultiply<<<gridDim, blockDim>>>(A.GetPointer(), T.lowerDiagonal.GetPointer(), T.diagonal.GetPointer(), T.upperDiagonal.GetPointer(), C.GetPointer(), A.nRows, alpha, beta);
		else
			kernels::NaiveMultiply<<<gridDim, blockDim>>>(A.GetPointer(), T.upperDiagonal.GetPointer() - 1, T.diagonal.GetPointer(), T.lowerDiagonal.GetPointer() + 1, C.GetPointer(), A.nRows, alpha,
														  beta);

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool ThomasAlgorithm(buffer::MemoryTile<ProviderT, DomainT>& out, const buffer::TridiagonalMemoryBuffer<ProviderT, DomainT>& A, const buffer::MemoryTile<ProviderT, DomainT>& rhs,
									   buffer::MemoryBuffer<ProviderT, DomainT>& workBuffer, const MatrixOperation opB) noexcept
	{
		static_assert(OnDevice<ProviderT>());

		static constexpr auto traits = device::cuda::DeviceTraits<DomainT> {};
		if (opB == MatrixOperation::None)
			kernels::NaiveThomasAlgorithm<<<traits.nBlocks, traits.nThreadsPerBlock>>>(out.GetPointer(), A.lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), A.upperDiagonal.GetPointer(),
																					   rhs.GetPointer(), workBuffer.GetPointer(), out.nRows, out.nCols);
		else
			kernels::NaiveThomasAlgorithm<<<traits.nBlocks, traits.nThreadsPerBlock>>>(out.GetPointer(), A.upperDiagonal.GetPointer() - 1, A.diagonal.GetPointer(), A.lowerDiagonal.GetPointer() + 1,
																					   rhs.GetPointer(), workBuffer.GetPointer(), out.nRows, out.nCols);

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool LuSolve(buffer::MemoryTile<ProviderT, DomainT>& out, const buffer::TridiagonalMemoryBuffer<ProviderT, DomainT>& A, buffer::MemoryBuffer<ProviderT, DomainT>& workBuffer,
							   const MatrixOperation opA) noexcept
	{
		const auto& cuSparseHandle = detail::CusparseHandle();

		const auto& lowerDiagonal = opA == MatrixOperation::None ? A.lowerDiagonal : A.upperDiagonal;
		const auto& upperDiagonal = opA == MatrixOperation::None ? A.upperDiagonal : A.lowerDiagonal;

		if (workBuffer.size == 0)
		{
			if constexpr (DomainT == MathDomain::Float)
			{
				if (cusparseSgtsv2_nopivot_bufferSizeExt(cuSparseHandle, out.nRows, out.nCols, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(), out.GetPointer(),
														 out.leadingDimension, &workBuffer.size) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
					return false;
			}
			else if constexpr (DomainT == MathDomain::Double)
			{
				if (cusparseDgtsv2_nopivot_bufferSizeExt(cuSparseHandle, out.nRows, out.nCols, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(), out.GetPointer(),
														 out.leadingDimension, &workBuffer.size) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
					return false;
			}
			else
				StaticAssertFail<DomainT>();

			if (!Alloc(workBuffer))
				return false;
		}

		if constexpr (DomainT == MathDomain::Float)
		{
			if (cusparseSgtsv2_nopivot(cuSparseHandle, out.nRows, out.nCols, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(), out.GetPointer(), out.leadingDimension,
									   workBuffer.GetPointer()) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (DomainT == MathDomain::Double)
		{
			if (cusparseDgtsv2_nopivot(cuSparseHandle, out.nRows, out.nCols, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(), out.GetPointer(), out.leadingDimension,
									   workBuffer.GetPointer()) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;
		}
		else
			StaticAssertFail<DomainT>();

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool Transpose(MemoryTile<DomainT>& out, const MemoryTile<DomainT>& in) noexcept
	{
		static constexpr auto zero = typename DomainTraits<DomainT>::Type(0);
		static constexpr auto one = typename DomainTraits<DomainT>::Type(1);

		assert(in.pointer != out.pointer);
		const auto& handle = detail::CublasHandle();
		if constexpr (DomainT == MathDomain::Float)
		{
			cublasSgeam(handle, cublasOperation_t::CUBLAS_OP_T, cublasOperation_t::CUBLAS_OP_N, in.nCols, in.nRows, &one, in.GetPointer(), in.nRows, &zero, out.GetPointer(), in.nCols,
						out.GetPointer(), in.nCols);
		}
		else if constexpr (DomainT == MathDomain::Double)
		{
			cublasDgeam(handle, cublasOperation_t::CUBLAS_OP_T, cublasOperation_t::CUBLAS_OP_N, in.nCols, in.nRows, &one, in.GetPointer(), in.nRows, &zero, out.GetPointer(), in.nCols,
						out.GetPointer(), in.nCols);
		}
		else
			StaticAssertFail<DomainT>();

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedTridiagonalSolver(buffer::MemoryTile<ProviderT, DomainT>& out, buffer::TridiagonalMemoryTile<ProviderT, DomainT>& A, buffer::MemoryBuffer<ProviderT, DomainT>& workBuffer,
												const MatrixOperation opA) noexcept
	{
		const auto& cuSparseHandle = detail::CusparseHandle();

		auto& lowerDiagonal = opA == MatrixOperation::None ? A.lowerDiagonal : A.upperDiagonal;
		auto& upperDiagonal = opA == MatrixOperation::None ? A.upperDiagonal : A.lowerDiagonal;

		// https://docs.nvidia.com/cuda/cusparse/index.html#gtsv2stridedbatch
		if (workBuffer.size == 0)
		{
			if constexpr (DomainT == MathDomain::Float)
			{
				if (cusparseSgtsv2StridedBatch_bufferSizeExt(cuSparseHandle, out.nRows, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(), out.GetPointer(), out.nCols,
															 out.leadingDimension, &workBuffer.size) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
					return false;
			}
			else if constexpr (DomainT == MathDomain::Double)
			{
				if (cusparseDgtsv2StridedBatch_bufferSizeExt(cuSparseHandle, out.nRows, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(), out.GetPointer(), out.nCols,
															 out.leadingDimension, &workBuffer.size) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
					return false;
			}
			else
				StaticAssertFail<DomainT>();

			if (!Alloc(workBuffer))
				return false;
		}

		if constexpr (DomainT == MathDomain::Float)
		{
			if (cusparseSgtsv2StridedBatch(cuSparseHandle, out.nRows, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(), out.GetPointer(), out.nCols,
										   out.leadingDimension, workBuffer.GetPointer()) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (DomainT == MathDomain::Double)
		{
			if (cusparseDgtsv2StridedBatch(cuSparseHandle, out.nRows, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(), out.GetPointer(), out.nCols,
										   out.leadingDimension, workBuffer.GetPointer()) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;
		}
		else
			StaticAssertFail<DomainT>();

		return device::cuda::CheckForErrors();
	}

	template<MathDomain DomainT>
	[[nodiscard]] bool InterleavedThomasAlgorithm(buffer::MemoryTile<ProviderT, DomainT>& out, buffer::TridiagonalMemoryTile<ProviderT, DomainT>& A,
												  buffer::MemoryBuffer<ProviderT, DomainT>& workBuffer, const MatrixOperation opA) noexcept
	{
		// TODO: didn't manage to get this working, use the strided version for now
		const auto& cuSparseHandle = detail::CusparseHandle();

		auto& lowerDiagonal = opA == MatrixOperation::None ? A.lowerDiagonal : A.upperDiagonal;
		auto& upperDiagonal = opA == MatrixOperation::None ? A.upperDiagonal : A.lowerDiagonal;

		// https://docs.nvidia.com/cuda/cusparse/index.html#gtsvInterleavedBatch
		static constexpr auto solverAlgorithm = 0;	  // cuThomas

		if (workBuffer.size == 0)
		{
			if constexpr (DomainT == MathDomain::Float)
			{
				if (cusparseSgtsvInterleavedBatch_bufferSizeExt(cuSparseHandle, solverAlgorithm, out.nRows, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(),
																out.GetPointer(), out.nCols, &workBuffer.size) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
					return false;
			}
			else if constexpr (DomainT == MathDomain::Double)
			{
				if (cusparseDgtsvInterleavedBatch_bufferSizeExt(cuSparseHandle, solverAlgorithm, out.nRows, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(),
																out.GetPointer(), out.nCols, &workBuffer.size) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
					return false;
			}
			else
				StaticAssertFail<DomainT>();

			if (!Alloc(workBuffer))
				return false;
		}

		if constexpr (DomainT == MathDomain::Float)
		{
			if (cusparseSgtsvInterleavedBatch(cuSparseHandle, solverAlgorithm, out.nRows, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(), out.GetPointer(), out.nCols,
											  workBuffer.GetPointer()) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (DomainT == MathDomain::Double)
		{
			if (cusparseDgtsvInterleavedBatch(cuSparseHandle, solverAlgorithm, out.nRows, lowerDiagonal.GetPointer(), A.diagonal.GetPointer(), upperDiagonal.GetPointer(), out.GetPointer(), out.nCols,
											  workBuffer.GetPointer()) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;
		}
		else
			StaticAssertFail<DomainT>();

		return device::cuda::CheckForErrors();
	}


	template<MathDomain DomainT>
	[[nodiscard]] bool BatchedTransposedKroneckerProduct(MemoryCube<DomainT>& T, const MemoryTile<DomainT>& x, const MemoryTile<DomainT>& y, const typename DomainTraits<DomainT>::Type alpha)
	{
		static constexpr auto nStreams = 32;
		cudaStream_t streams[nStreams];

		for (std::size_t i = 0; i < nStreams; i++)
		{
			if (cudaStreamCreate(&streams[i]) != cudaError_t::cudaSuccess)
				return false;
		}

		const auto& handle = detail::CublasHandle();
		const auto nCubesPerStream = (T.nCubes + nStreams) / nStreams;

		std::size_t cubeStart = 0;
		std::size_t cubeEnd = nCubesPerStream;

		MemoryTile<DomainT> cache1 { T.pointer, T.nRows, T.nCols };
		MemoryBuffer<DomainT> cache2 { x.pointer, x.nRows };
		MemoryBuffer<DomainT> cache3 { y.pointer, y.nRows };

		const auto tOffset = T.nRows * T.nCols * T.ElementarySize();
		const auto xOffset = x.nRows * x.ElementarySize();
		const auto yOffset = y.nRows * y.ElementarySize();
		for (std::size_t i = 0; i < nStreams; i++)
		{
			if (cublasSetStream(handle, streams[i]) != cublasStatus_t::CUBLAS_STATUS_SUCCESS)
				return false;
			for (std::size_t j = cubeStart; j < cubeEnd; ++j)
			{
				if (!KroneckerProduct(cache1, cache2, cache3, alpha))
					return false;

				cache1.pointer += tOffset;
				cache2.pointer += xOffset;
				cache3.pointer += yOffset;
			}

			cubeStart = cubeEnd;
			cubeEnd = std::min(cubeEnd + nCubesPerStream, static_cast<size_t>(T.nCubes));

			if (cubeStart == T.nCubes)
				break;
		}

		for (std::size_t i = 0; i < nStreams; i++)
		{
			if (cudaStreamDestroy(streams[i]) != cudaError_t::cudaSuccess)
				return false;
		}

		// reset stream
		if (cublasSetStream(handle, nullptr) != cublasStatus_t::CUBLAS_STATUS_SUCCESS)
			return false;

		device::cuda::Synchronize();
		return device::cuda::CheckForErrors();
	}

#ifdef __CUDACC__
	REGISTER_TEMPLATE_3_1(, Add, MemoryBuffer, const MemoryBuffer, const MemoryBuffer, );
	REGISTER_TEMPLATE_2_1(, AddEqual, MemoryBuffer, const MemoryBuffer, );
	REGISTER_TEMPLATE_2_X_2_FP_ONLY(, AddEqualMatrix, MemoryTile, const MemoryTile, const MatrixOperation COMMA const MatrixOperation);
	REGISTER_TEMPLATE_1_1(, Scale, MemoryBuffer, );
	REGISTER_TEMPLATE_2(, ScaleColumns, MemoryTile, const MemoryBuffer, );
	REGISTER_TEMPLATE_3_1(, ElementWiseProduct, MemoryBuffer, const MemoryBuffer, const MemoryBuffer, );
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(, SubMultiply, MemoryTile, const MemoryTile, const MemoryTile,
									const std::size_t COMMA const std::size_t COMMA const std::size_t COMMA const MatrixOperation COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(, BatchedMultiply, MemoryCube, const MemoryCube, const MemoryCube,
									const std::size_t COMMA const std::size_t COMMA const MatrixOperation COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(, Dot, MemoryBuffer, const MemoryTile, const MemoryBuffer, const MatrixOperation);
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(, BatchedDot, MemoryTile, const MemoryCube, const MemoryTile, const std::size_t COMMA const std::size_t COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_1_FP_ONLY(, KroneckerProduct, MemoryTile, const MemoryBuffer, const MemoryBuffer, );
	REGISTER_TEMPLATE_RET_1_FP_ONLY(, ArgAbsMin, int&, const MemoryBuffer, );
	REGISTER_TEMPLATE_RET_1_FP_ONLY(, ColumnWiseArgAbsMin, buffer::MemoryBuffer<Provider::cuBlas COMMA MathDomain::Int>&, const MemoryTile, );
	REGISTER_TEMPLATE_RET_1_FP_ONLY(, ArgAbsMax, int&, const MemoryBuffer, );
	REGISTER_TEMPLATE_RET_1_FP_ONLY(, ColumnWiseArgAbsMax, buffer::MemoryBuffer<Provider::cuBlas COMMA MathDomain::Int>&, const MemoryTile, );
	REGISTER_TEMPLATE_RETX_1_FP_ONLY(, EuclideanNorm, const MemoryBuffer, );
	REGISTER_TEMPLATE_FP_ONLY(, LuFactorization, MemoryTile, COMMA MemoryBuffer<MathDomain::Int>&);
	REGISTER_TEMPLATE_2_FP_ONLY(, LuSolve, const MemoryTile, MemoryTile, COMMA const MemoryBuffer<MathDomain::Int>& COMMA MatrixOperation);
	REGISTER_TEMPLATE_3_FP_ONLY(, QrFactorization, MemoryTile, MemoryBuffer, MemoryBuffer, );
	REGISTER_TEMPLATE_4_FP_ONLY(, QrSolve, const MemoryTile, MemoryTile, const MemoryBuffer, MemoryBuffer, COMMA MatrixOperation);
	REGISTER_TEMPLATE_FP_ONLY(, AllocateCsrHandle, SparseMemoryTile, );
	REGISTER_TEMPLATE_FP_ONLY(, FreeCsrHandle, SparseMemoryTile, );
	REGISTER_TEMPLATE_2_1_FP_ONLY(, SparseAddEqual, MemoryBuffer, const SparseMemoryBuffer, );
	REGISTER_TEMPLATE_4_X_2_FP_ONLY(, SparseDot, MemoryBuffer, const SparseMemoryTile, const MemoryBuffer, MemoryBuffer, COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(, BatchedSparseDot, MemoryTile, const SparseMemoryCube, const MemoryTile,
									const std::size_t COMMA const std::size_t COMMA const std::size_t COMMA const MatrixOperation);
	REGISTER_TEMPLATE_4_X_2_FP_ONLY(, SparseMultiply, MemoryTile, const SparseMemoryTile, const MemoryTile, MemoryBuffer, COMMA const bool COMMA const MatrixOperation);
	REGISTER_TEMPLATE_4_X_2_FP_ONLY(, BatchedSparseMultiply, MemoryCube, const SparseMemoryCube, const MemoryCube, MemoryBuffer,
									COMMA const bool COMMA const std::size_t COMMA const std::size_t COMMA const std::size_t COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_FP_ONLY(, SparseQrSolve, const SparseMemoryTile, const MemoryTile, MemoryTile, );
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(, Dot, MemoryBuffer, const TridiagonalMemoryBuffer, const MemoryBuffer, const MatrixOperation);
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(, Multiply, MemoryTile, const TridiagonalMemoryBuffer, const MemoryTile, const MatrixOperation);
	REGISTER_TEMPLATE_4_FP_ONLY(, ThomasAlgorithm, MemoryTile, const TridiagonalMemoryBuffer, const MemoryTile, MemoryBuffer, COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_FP_ONLY(, LuSolve, MemoryTile, const TridiagonalMemoryBuffer, MemoryBuffer, COMMA const MatrixOperation);
	REGISTER_TEMPLATE_2_FP_ONLY(, Transpose, MemoryTile, const MemoryTile);
	REGISTER_TEMPLATE_3_FP_ONLY(, BatchedTridiagonalSolver, MemoryTile, TridiagonalMemoryTile, MemoryBuffer, COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_FP_ONLY(, InterleavedThomasAlgorithm, MemoryTile, TridiagonalMemoryTile, MemoryBuffer, COMMA const MatrixOperation);
	REGISTER_TEMPLATE_3_1_FP_ONLY(, BatchedTransposedKroneckerProduct, MemoryCube, const MemoryTile, const MemoryTile);
#endif
}	 // namespace la::routines::cuda
