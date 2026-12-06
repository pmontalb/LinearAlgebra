#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level1.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include <Simd.h>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace la::host::kernel
{
	// ------------------------------------------------------------------------
	// Sparse Level 2: CSR SpMV  y = alpha * op(A) * x + beta * y
	// ------------------------------------------------------------------------

	template<typename RealT>
		requires(std::floating_point<RealT> || std::is_arithmetic_v<RealT>)
	LA_ALWAYS_INLINE constexpr void CsrSpMv(RealT* const __restrict y, const RealT* const __restrict values, const int* const __restrict colIdx, const int* const __restrict rowPtr,
											const std::size_t nRows, const std::size_t nCols, const RealT* const __restrict x, const MatrixOperation opA, const RealT alpha, const RealT beta) noexcept
	{
		const bool betaIsZero = la::IsEqual(beta, RealT { 0 });
		const bool betaIsOne = la::IsEqual(beta, RealT { 1 });

		if (opA == MatrixOperation::None)
		{
			const auto runRows = [&](auto&& updateRow) LA_NOEXCEPT_ALWAYS_INLINE
			{
				for (std::size_t r = 0; r < nRows; ++r)
				{
					const auto begin = static_cast<std::size_t>(rowPtr[r]);
					const auto end = static_cast<std::size_t>(rowPtr[r + 1]);
					RealT sum = RealT { 0 };
					std::size_t k = begin;

					if (!std::is_constant_evaluated())
					{
						if constexpr (std::floating_point<RealT> && simd::LaneCount<RealT>() > 1)
						{
							constexpr std::size_t lanes = simd::LaneCount<RealT>();
							if (end - begin >= lanes)
							{
								using PackT = simd::Pack<RealT, lanes>;
								PackT acc = PackT::Zero();
								if (end - begin >= 4 * lanes)
								{
									PackT acc0 = PackT::Zero();
									PackT acc1 = PackT::Zero();
									PackT acc2 = PackT::Zero();
									PackT acc3 = PackT::Zero();
									for (; k + 4 * lanes <= end; k += 4 * lanes)
									{
										acc0 = simd::Fma(PackT::LoadUnaligned(values + k), simd::Gather<RealT, lanes>(x, colIdx + k), acc0);
										acc1 = simd::Fma(PackT::LoadUnaligned(values + k + lanes), simd::Gather<RealT, lanes>(x, colIdx + k + lanes), acc1);
										acc2 = simd::Fma(PackT::LoadUnaligned(values + k + 2 * lanes), simd::Gather<RealT, lanes>(x, colIdx + k + 2 * lanes), acc2);
										acc3 = simd::Fma(PackT::LoadUnaligned(values + k + 3 * lanes), simd::Gather<RealT, lanes>(x, colIdx + k + 3 * lanes), acc3);
									}
									acc = (acc0 + acc1) + (acc2 + acc3);
								}
								for (; k + lanes <= end; k += lanes)
								{
									const PackT vA = PackT::LoadUnaligned(values + k);
									const PackT vX = simd::Gather<RealT, lanes>(x, colIdx + k);
									acc = simd::Fma(vA, vX, acc);
								}
								sum = simd::HorizontalSum(acc);
							}
							if constexpr (lanes >= 8)
							{
								constexpr std::size_t halfLanes = lanes / 2;
								if (k + halfLanes <= end)
								{
									using HalfPackT = simd::Pack<RealT, halfLanes>;
									const HalfPackT vA = HalfPackT::LoadUnaligned(values + k);
									const HalfPackT vX = simd::Gather<RealT, halfLanes>(x, colIdx + k);
									sum += simd::HorizontalSum(vA * vX);
									k += halfLanes;
								}
							}
						}
					}
					for (; k < end; ++k)
						sum += values[k] * x[static_cast<std::size_t>(colIdx[k])];

					updateRow(r, sum);
				}
			};

			if (betaIsZero)
				runRows([&](const std::size_t r, const RealT sum) LA_NOEXCEPT_ALWAYS_INLINE { y[r] = alpha * sum; });
			else if (betaIsOne)
				runRows([&](const std::size_t r, const RealT sum) LA_NOEXCEPT_ALWAYS_INLINE { y[r] += alpha * sum; });
			else
				runRows([&](const std::size_t r, const RealT sum) LA_NOEXCEPT_ALWAYS_INLINE { y[r] = beta * y[r] + alpha * sum; });
		}
		else
		{
			if (betaIsZero)
				host::kernel::Zero(y, nCols);
			else if (!betaIsOne && nCols > 0)
				host::kernel::Scale(y, beta, nCols);

			if (la::IsEqual(alpha, RealT { 0 }))
				return;

			for (std::size_t r = 0; r < nRows; ++r)
			{
				const RealT ax = alpha * x[r];
				if (la::IsEqual(ax, RealT { 0 }))
					continue;
				const auto begin = static_cast<std::size_t>(rowPtr[r]);
				const auto end = static_cast<std::size_t>(rowPtr[r + 1]);
				SparseAxpy(y, values + begin, colIdx + begin, end - begin, ax);
			}
		}
	}

	template<typename RealT>
	LA_ALWAYS_INLINE void BatchedCsrSpMv(RealT* const __restrict y, const std::size_t ldY, const RealT* const __restrict values, const int* const __restrict colIndices,
										 const int* const __restrict rowPtr, const std::size_t nRows, const std::size_t nCols, const std::size_t nCubes, const RealT* const __restrict x,
										 const std::size_t ldX, const std::size_t strideRows, const std::size_t strideValues, const std::size_t strideX, const MatrixOperation opB, const RealT alpha,
										 const RealT beta) noexcept
	{
		LA_ASSUME(y != nullptr);
		LA_ASSUME(values != nullptr);
		LA_ASSUME(colIndices != nullptr);
		LA_ASSUME(rowPtr != nullptr);
		LA_ASSUME(x != nullptr);
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_ASSUME(nCubes > 0);

		for (std::size_t k = 0; k < nCubes; ++k)
		{
			const std::size_t valOff = (strideRows * strideValues > 0) ? k * strideValues : 0;
			const std::size_t rowOff = (strideRows * strideValues > 0) ? k * strideRows : 0;
			const std::size_t xOff = (strideX > 0) ? k * ldX : 0;
			CsrSpMv(y + k * ldY, values + valOff, colIndices + valOff, rowPtr + rowOff, nRows, nCols, x + xOff, opB, alpha, beta);
		}
	}
}	 // namespace la::host::kernel
