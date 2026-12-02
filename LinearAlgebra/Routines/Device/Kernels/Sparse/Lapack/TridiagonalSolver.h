#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Assert.h"

#include <cstddef>

#ifdef LA_USE_CUDA

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] bool ThomasAlgorithm(RealT* const __restrict out, const std::size_t ldOut, const RealT* const __restrict lower, const RealT* const __restrict diag,
									   const RealT* const __restrict upper, const RealT* const __restrict rhs, const std::size_t ldRhs, RealT* const __restrict workBuffer,
									   const std::size_t nRows, const std::size_t nCols, const MatrixOperation opB) noexcept;

	template<typename RealT>
	[[nodiscard]] bool CyclicShermanMorrisonSetup(RealT* const __restrict diag, RealT* const __restrict u, RealT* const __restrict deviceScalars, const std::size_t nRows,
												  const RealT bottomLeft, const RealT topRight) noexcept;

	template<typename RealT>
	[[nodiscard]] bool CyclicShermanMorrisonFinalize(RealT* const __restrict deviceScalars, const RealT* const __restrict z, const std::size_t nRows) noexcept;

	template<typename RealT>
	[[nodiscard]] bool CyclicShermanMorrisonUpdate(RealT* const __restrict X, const RealT* const __restrict z, const RealT* const __restrict deviceScalars,
												   const std::size_t nRows, const std::size_t nCols, const std::size_t ldX) noexcept;

	extern template bool ThomasAlgorithm(float* const __restrict, const std::size_t, const float* const __restrict, const float* const __restrict, const float* const __restrict,
										 const float* const __restrict, const std::size_t, float* const __restrict, const std::size_t, const std::size_t,
										 const MatrixOperation) noexcept;
	extern template bool ThomasAlgorithm(double* const __restrict, const std::size_t, const double* const __restrict, const double* const __restrict,
										 const double* const __restrict, const double* const __restrict, const std::size_t, double* const __restrict, const std::size_t,
										 const std::size_t, const MatrixOperation) noexcept;

	extern template bool CyclicShermanMorrisonSetup(float* const __restrict, float* const __restrict, float* const __restrict, const std::size_t, const float,
													const float) noexcept;
	extern template bool CyclicShermanMorrisonSetup(double* const __restrict, double* const __restrict, double* const __restrict, const std::size_t, const double,
													const double) noexcept;

	extern template bool CyclicShermanMorrisonFinalize(float* const __restrict, const float* const __restrict, const std::size_t) noexcept;
	extern template bool CyclicShermanMorrisonFinalize(double* const __restrict, const double* const __restrict, const std::size_t) noexcept;

	extern template bool CyclicShermanMorrisonUpdate(float* const __restrict, const float* const __restrict, const float* const __restrict, const std::size_t, const std::size_t,
													 const std::size_t) noexcept;
	extern template bool CyclicShermanMorrisonUpdate(double* const __restrict, const double* const __restrict, const double* const __restrict, const std::size_t,
													 const std::size_t, const std::size_t) noexcept;
}	 // namespace la::routines::cuda

#else

namespace la::routines::cuda
{
	template<typename RealT>
	[[nodiscard]] inline bool ThomasAlgorithm(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const RealT* const __restrict,
											  const RealT* const __restrict, const RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t,
											  const std::size_t, const MatrixOperation) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool CyclicShermanMorrisonSetup(RealT* const __restrict, RealT* const __restrict, RealT* const __restrict, const std::size_t, const RealT,
														 const RealT) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool CyclicShermanMorrisonFinalize(RealT* const __restrict, const RealT* const __restrict, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}

	template<typename RealT>
	[[nodiscard]] inline bool CyclicShermanMorrisonUpdate(RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict, const std::size_t,
														  const std::size_t, const std::size_t) noexcept
	{
		assert(false);
		return false;
	}
}	 // namespace la::routines::cuda

#endif
