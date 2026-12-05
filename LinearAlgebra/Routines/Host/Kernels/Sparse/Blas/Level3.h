#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level2.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include "Utilities/CompileTimeFor.h"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace la::host::kernel
{
	// ------------------------------------------------------------------------
	// Sparse Level 3: CSR SpMM  A = alpha * op(B) * C + beta * A (col-major A, C)
	// ------------------------------------------------------------------------

	template<typename RealT>
		requires (std::floating_point<RealT> || std::is_arithmetic_v<RealT>)
	LA_ALWAYS_INLINE constexpr void CsrSpMm(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict values, const int* const __restrict colIdx,
											 const int* const __restrict rowPtr, const std::size_t nRowsB, const std::size_t nColsB, const RealT* const __restrict C, const std::size_t ldC,
											 const std::size_t nColsC, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		if (opB == MatrixOperation::None)
		{
			const bool betaIsZero = la::IsEqual(beta, RealT { 0 });
			const bool betaIsOne = la::IsEqual(beta, RealT { 1 });

			const auto runBlock = [&](auto&& updateRow) LA_NOEXCEPT_ALWAYS_INLINE
			{
				constexpr std::size_t colBlock = 4;
				std::size_t j = 0;
				for (; j + colBlock <= nColsC; j += colBlock)
				{
					std::array<const RealT*, colBlock> cCols {};
					std::array<RealT*, colBlock> aCols {};
					la::For<colBlock>(
						[&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE
						{
							cCols[c] = C + (j + c) * ldC;
							aCols[c] = A + (j + c) * ldA;
						});

					for (std::size_t r = 0; r < nRowsB; ++r)
					{
						const auto begin = static_cast<std::size_t>(rowPtr[r]);
						const auto end = static_cast<std::size_t>(rowPtr[r + 1]);
						std::array<RealT, colBlock> sum {};
						std::size_t k = begin;

						if (!std::is_constant_evaluated())
						{
							if constexpr (std::floating_point<RealT> && simd::LaneCount<RealT>() > 1)
							{
								constexpr std::size_t lanes = simd::LaneCount<RealT>();
								if (end - begin >= lanes)
								{
									using PackT = simd::Pack<RealT, lanes>;
									std::array<PackT, colBlock> acc {};
									la::For<colBlock>([&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE { acc[c] = PackT::Zero(); });
									for (; k + lanes <= end; k += lanes)
									{
										const PackT vB = PackT::LoadUnaligned(values + k);
										la::For<colBlock>(
											[&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE
											{
												const PackT vC = simd::Gather<RealT, lanes>(cCols[c], colIdx + k);
												acc[c] = simd::Fma(vB, vC, acc[c]);
											});
									}
									la::For<colBlock>([&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE { sum[c] = simd::HorizontalSum(acc[c]); });
								}
								if constexpr (lanes >= 8)
								{
									constexpr std::size_t halfLanes = lanes / 2;
									if (k + halfLanes <= end)
									{
										using HalfPackT = simd::Pack<RealT, halfLanes>;
										const HalfPackT vB = HalfPackT::LoadUnaligned(values + k);
										la::For<colBlock>(
											[&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE
											{
												const HalfPackT vC = simd::Gather<RealT, halfLanes>(cCols[c], colIdx + k);
												sum[c] += simd::HorizontalSum(vB * vC);
											});
										k += halfLanes;
									}
								}
							}
						}

						for (; k < end; ++k)
						{
							const RealT bVal = values[k];
							const auto cRow = static_cast<std::size_t>(colIdx[k]);
							la::For<colBlock>([&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE { sum[c] += bVal * cCols[c][cRow]; });
						}

						updateRow(aCols, r, sum);
					}
				}
				for (; j < nColsC; ++j)
					CsrSpMv(A + j * ldA, values, colIdx, rowPtr, nRowsB, nColsB, C + j * ldC, MatrixOperation::None, alpha, beta);
			};

			if (betaIsZero)
			{
				runBlock(
					[&](auto& aCols, const std::size_t r, const auto& sum) LA_NOEXCEPT_ALWAYS_INLINE
					{
						la::For<4>([&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE { aCols[c][r] = alpha * sum[c]; });
					});
			}
			else if (betaIsOne)
			{
				runBlock(
					[&](auto& aCols, const std::size_t r, const auto& sum) LA_NOEXCEPT_ALWAYS_INLINE
					{
						la::For<4>([&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE { aCols[c][r] += alpha * sum[c]; });
					});
			}
			else
			{
				runBlock(
					[&](auto& aCols, const std::size_t r, const auto& sum) LA_NOEXCEPT_ALWAYS_INLINE
					{
						la::For<4>([&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE { aCols[c][r] = beta * aCols[c][r] + alpha * sum[c]; });
					});
			}
		}
		else
		{
			for (std::size_t j = 0; j < nColsC; ++j)
				CsrSpMv(A + j * ldA, values, colIdx, rowPtr, nRowsB, nColsB, C + j * ldC, MatrixOperation::Transpose, alpha, beta);
		}
	}

	// ------------------------------------------------------------------------
	// Compressed Format Conversion: CSR <-> CSC in O(nnz + srcOuter + dstOuter)
	// ------------------------------------------------------------------------

	template<typename RealT>
	struct CompressedSparseData
	{
		std::vector<RealT> values;
		std::vector<int> innerIndices;
		std::vector<int> outerPointers;
	};

	template<typename RealT>
	[[nodiscard]] inline CompressedSparseData<RealT> ConvertCompressedFormat(const RealT* const __restrict srcValues, const int* const __restrict srcInnerIdx,
																			 const int* const __restrict srcOuterPtr, const std::size_t srcOuterSize, const std::size_t dstOuterSize)
	{
		CompressedSparseData<RealT> out;
		out.outerPointers.assign(dstOuterSize + 1, 0);
		if (srcOuterSize == 0 || dstOuterSize == 0)
			return out;

		const auto nnz = static_cast<std::size_t>(srcOuterPtr[srcOuterSize]);
		if (nnz == 0)
			return out;

		out.values.resize(nnz);
		out.innerIndices.resize(nnz);

		for (std::size_t k = 0; k < nnz; ++k)
			++out.outerPointers[static_cast<std::size_t>(srcInnerIdx[k]) + 1];

		for (std::size_t d = 0; d < dstOuterSize; ++d)
			out.outerPointers[d + 1] += out.outerPointers[d];

		std::vector<int> nextPos = out.outerPointers;
		for (std::size_t s = 0; s < srcOuterSize; ++s)
		{
			const auto begin = static_cast<std::size_t>(srcOuterPtr[s]);
			const auto end = static_cast<std::size_t>(srcOuterPtr[s + 1]);
			for (std::size_t k = begin; k < end; ++k)
			{
				const auto d = static_cast<std::size_t>(srcInnerIdx[k]);
				const auto pos = static_cast<std::size_t>(nextPos[d]++);
				out.innerIndices[pos] = static_cast<int>(s);
				out.values[pos] = srcValues[k];
			}
		}

		return out;
	}

	// ------------------------------------------------------------------------
	// CSR x CSR -> CSR SpGEMM (Gustavson's row-by-row algorithm)
	// ------------------------------------------------------------------------

	template<typename RealT>
	[[nodiscard]] inline CompressedSparseData<RealT> CsrSpGemm(const RealT* const __restrict aValues, const int* const __restrict aColIdx, const int* const __restrict aRowPtr,
															   const std::size_t m, const RealT* const __restrict bValues, const int* const __restrict bColIdx,
															   const int* const __restrict bRowPtr, const std::size_t n)
	{
		CompressedSparseData<RealT> out;
		out.outerPointers.assign(m + 1, 0);
		if (m == 0 || n == 0)
			return out;

		std::vector<int> marker(n, -1);
		std::vector<RealT> acc(n, RealT { 0 });
		std::vector<int> rowCols;

		for (std::size_t i = 0; i < m; ++i)
		{
			const auto rowTag = static_cast<int>(i);
			rowCols.clear();

			const auto aBegin = static_cast<std::size_t>(aRowPtr[i]);
			const auto aEnd = static_cast<std::size_t>(aRowPtr[i + 1]);
			for (std::size_t ka = aBegin; ka < aEnd; ++ka)
			{
				const auto colA = static_cast<std::size_t>(aColIdx[ka]);
				const RealT valA = aValues[ka];
				const auto bBegin = static_cast<std::size_t>(bRowPtr[colA]);
				const auto bEnd = static_cast<std::size_t>(bRowPtr[colA + 1]);
				for (std::size_t kb = bBegin; kb < bEnd; ++kb)
				{
					const int colB = bColIdx[kb];
					const auto colBIdx = static_cast<std::size_t>(colB);
					if (marker[colBIdx] != rowTag)
					{
						marker[colBIdx] = rowTag;
						acc[colBIdx] = valA * bValues[kb];
						rowCols.push_back(colB);
					}
					else
					{
						acc[colBIdx] += valA * bValues[kb];
					}
				}
			}

			std::sort(rowCols.begin(), rowCols.end());
			for (const int col : rowCols)
			{
				const RealT v = acc[static_cast<std::size_t>(col)];
				if (!la::IsEqual(v, RealT { 0 }))
				{
					out.innerIndices.push_back(col);
					out.values.push_back(v);
				}
			}
			out.outerPointers[i + 1] = static_cast<int>(out.values.size());
		}

		return out;
	}

	template<typename RealT>
	LA_ALWAYS_INLINE void BatchedCsrSpMm(RealT* const __restrict A, const std::size_t ldA, const std::size_t strideA, const RealT* const __restrict values,
										 const int* const __restrict colIndices, const int* const __restrict rowPtr, const std::size_t nRowsB, const std::size_t nColsB,
										 const std::size_t nCubes, const RealT* const __restrict C, const std::size_t ldC, const std::size_t strideC,
										 const std::size_t nColsC, const std::size_t strideRows, const std::size_t strideValues, const MatrixOperation opB,
										 const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(values != nullptr);
		LA_ASSUME(colIndices != nullptr);
		LA_ASSUME(rowPtr != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRowsB > 0);
		LA_ASSUME(nColsB > 0);
		LA_ASSUME(nColsC > 0);
		LA_ASSUME(nCubes > 0);

		for (std::size_t k = 0; k < nCubes; ++k)
		{
			const std::size_t valOff = (strideValues > 0) ? k * strideValues : 0;
			const std::size_t rowOff = (strideValues > 0) ? k * strideRows : 0;
			const std::size_t cOff = (strideC > 0) ? k * strideC : 0;
			CsrSpMm(A + k * strideA, ldA, values + valOff, colIndices + valOff, rowPtr + rowOff, nRowsB, nColsB, C + cOff, ldC, nColsC, opB, alpha, beta);
		}
	}
}	 // namespace la::host::kernel
