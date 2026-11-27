#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>
#include <cstdint>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool LuFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, int* const __restrict pivot) noexcept;
	template<typename RealT>
	[[nodiscard]] bool LuSolve(const RealT* const __restrict luFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
							   const std::size_t nColsRhs, const std::size_t ldRhs, const int* const __restrict pivot, const MatrixOperation opA) noexcept;
	template<typename RealT>
	[[nodiscard]] bool QrFactorization(RealT* const __restrict A, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict tau, std::uintptr_t& workPtr,
									   std::size_t& workSize) noexcept;
	template<typename RealT>
	[[nodiscard]] bool QrSolve(const RealT* const __restrict qrFactorization, const std::size_t nRows, const std::size_t ldA, RealT* const __restrict rhs,
							   const std::size_t nColsRhs, const std::size_t ldRhs, const RealT* const __restrict tau, const std::uintptr_t workPtr, const std::size_t workSize,
							   const MatrixOperation opA) noexcept;

	extern template bool LuFactorization(float* const __restrict, const std::size_t, const std::size_t, int* const __restrict) noexcept;
	extern template bool LuFactorization(double* const __restrict, const std::size_t, const std::size_t, int* const __restrict) noexcept;

	extern template bool LuSolve(const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
								 const int* const __restrict, const MatrixOperation) noexcept;
	extern template bool LuSolve(const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
								 const int* const __restrict, const MatrixOperation) noexcept;

	extern template bool QrFactorization(float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, std::uintptr_t&, std::size_t&) noexcept;
	extern template bool QrFactorization(double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, std::uintptr_t&, std::size_t&) noexcept;

	extern template bool QrSolve(const float* const __restrict, const std::size_t, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
								 const float* const __restrict, const std::uintptr_t, const std::size_t, const MatrixOperation) noexcept;
	extern template bool QrSolve(const double* const __restrict, const std::size_t, const std::size_t, double* const __restrict, const std::size_t, const std::size_t,
								 const double* const __restrict, const std::uintptr_t, const std::size_t, const MatrixOperation) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool LuFactorization(RealT* const __restrict, const std::size_t, const std::size_t, int* const __restrict) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool LuSolve(const RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,
									  const int* const __restrict, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool QrFactorization(RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict, std::uintptr_t&, std::size_t&) noexcept
	{
		assert(false);
		return false;
	}
	template<typename RealT>
	[[nodiscard]] inline bool QrSolve(const RealT* const __restrict, const std::size_t, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,
									  const RealT* const __restrict, const std::uintptr_t, const std::size_t, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
