#include "TridiagonalSolver.h"
#include "Routines/Device/Cuda/Detail.cuh"
#include "Routines/Device/Cuda/DeviceManager.cuh"
#include "Routines/Device/Cuda/MemoryManager.h"

#include <type_traits>

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool TridiagonalLuSolve(RealT* const __restrict out, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
										  const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper, std::uintptr_t& workPtr,
										  std::size_t& workSize, const MatrixOperation opA) noexcept
	{
		LA_ASSUME(out != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(nRows >= 3);
		LA_ASSUME(nCols > 0);
		const auto& cuSparseHandle = detail::CusparseHandle();

		const RealT* const lowerDiagonal = opA == MatrixOperation::None ? lower : upper;
		const RealT* const upperDiagonal = opA == MatrixOperation::None ? upper : lower;

		if (workSize == 0)
		{
			if constexpr (std::is_same_v<RealT, float>)
			{
				if (cusparseSgtsv2_nopivot_bufferSizeExt(cuSparseHandle, static_cast<int>(nRows), static_cast<int>(nCols), lowerDiagonal, diag, upperDiagonal, out,
														 static_cast<int>(ldOut), &workSize) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
					return false;
			}
			else if constexpr (std::is_same_v<RealT, double>)
			{
				if (cusparseDgtsv2_nopivot_bufferSizeExt(cuSparseHandle, static_cast<int>(nRows), static_cast<int>(nCols), lowerDiagonal, diag, upperDiagonal, out,
														 static_cast<int>(ldOut), &workSize) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
					return false;
			}
			else
				StaticAssertFail<RealT>();

			if (workSize > 0)
			{
				void* ptr = nullptr;
				if (!Alloc(ptr, workSize))
					return false;
				workPtr = reinterpret_cast<std::uintptr_t>(ptr);
			}
		}

		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusparseSgtsv2_nopivot(cuSparseHandle, static_cast<int>(nRows), static_cast<int>(nCols), lowerDiagonal, diag, upperDiagonal, out, static_cast<int>(ldOut),
									   reinterpret_cast<void*>(workPtr)) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusparseDgtsv2_nopivot(cuSparseHandle, static_cast<int>(nRows), static_cast<int>(nCols), lowerDiagonal, diag, upperDiagonal, out, static_cast<int>(ldOut),
									   reinterpret_cast<void*>(workPtr)) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;
		}

		return device::cuda::CheckForErrors();
	}

	template<typename RealT>
	[[nodiscard]] bool BatchedTridiagonalSolver(RealT* const __restrict out, const std::size_t nRows, const std::size_t nCols, const std::size_t ldOut,
												const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
												std::uintptr_t& workPtr, std::size_t& workSize, const MatrixOperation opA) noexcept
	{
		LA_ASSUME(out != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(nRows >= 3);
		LA_ASSUME(nCols > 0);
		const auto& cuSparseHandle = detail::CusparseHandle();

		const RealT* const lowerDiagonal = opA == MatrixOperation::None ? lower : upper;
		const RealT* const upperDiagonal = opA == MatrixOperation::None ? upper : lower;

		if (workSize == 0)
		{
			if constexpr (std::is_same_v<RealT, float>)
			{
				if (cusparseSgtsv2StridedBatch_bufferSizeExt(cuSparseHandle, static_cast<int>(nRows), lowerDiagonal, diag, upperDiagonal, out, static_cast<int>(nCols),
															 static_cast<int>(ldOut), &workSize) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
					return false;
			}
			else if constexpr (std::is_same_v<RealT, double>)
			{
				if (cusparseDgtsv2StridedBatch_bufferSizeExt(cuSparseHandle, static_cast<int>(nRows), lowerDiagonal, diag, upperDiagonal, out, static_cast<int>(nCols),
															 static_cast<int>(ldOut), &workSize) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
					return false;
			}
			else
				StaticAssertFail<RealT>();

			if (workSize > 0)
			{
				void* ptr = nullptr;
				if (!Alloc(ptr, workSize))
					return false;
				workPtr = reinterpret_cast<std::uintptr_t>(ptr);
			}
		}

		if constexpr (std::is_same_v<RealT, float>)
		{
			if (cusparseSgtsv2StridedBatch(cuSparseHandle, static_cast<int>(nRows), lowerDiagonal, diag, upperDiagonal, out, static_cast<int>(nCols), static_cast<int>(ldOut),
										   reinterpret_cast<void*>(workPtr)) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;
		}
		else if constexpr (std::is_same_v<RealT, double>)
		{
			if (cusparseDgtsv2StridedBatch(cuSparseHandle, static_cast<int>(nRows), lowerDiagonal, diag, upperDiagonal, out, static_cast<int>(nCols), static_cast<int>(ldOut),
										   reinterpret_cast<void*>(workPtr)) != cusparseStatus_t::CUSPARSE_STATUS_SUCCESS)
				return false;
		}

		return device::cuda::CheckForErrors();
	}

	template bool TridiagonalLuSolve(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float* const __restrict,
									 const float* const __restrict, const float* const __restrict, std::uintptr_t&, std::size_t&, const MatrixOperation) noexcept;
	template bool TridiagonalLuSolve(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double* const __restrict,
									 const double* const __restrict, const double* const __restrict, std::uintptr_t&, std::size_t&, const MatrixOperation) noexcept;

	template bool BatchedTridiagonalSolver(float* const __restrict, const std::size_t, const std::size_t, const std::size_t, const float* const __restrict,
										   const float* const __restrict, const float* const __restrict, std::uintptr_t&, std::size_t&, const MatrixOperation) noexcept;
	template bool BatchedTridiagonalSolver(double* const __restrict, const std::size_t, const std::size_t, const std::size_t, const double* const __restrict,
										   const double* const __restrict, const double* const __restrict, std::uintptr_t&, std::size_t&, const MatrixOperation) noexcept;
}	 // namespace la::routines::cuda
