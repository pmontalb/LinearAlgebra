
#pragma once

#include "Utilities/Concepts.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Utilities/Compare.h"

#include <cassert>
#include <cstddef>
#include <type_traits>

namespace la::host::kernel
{
	namespace detail
	{
		template<typename RealT>
		SIMD_ALWAYS_INLINE constexpr void GemvAxpy(RealT* const __restrict y, const std::size_t incY, const RealT* const __restrict A, const RealT* const __restrict x, const std::size_t incX,
								const RealT alpha, const RealT beta, const std::size_t runLength, const std::size_t count, const std::size_t outerStride,
								const std::size_t innerStride = 1) noexcept
		{
			if (la::IsEqual(beta, RealT { 0 }))
			{
				for (std::size_t i = 0; i < runLength; ++i)
					y[i * incY] = RealT { 0 };
			}
			else if (la::IsNotEqual(beta, RealT { 1 }))
			{
				for (std::size_t i = 0; i < runLength; ++i)
					y[i * incY] *= beta;
			}

			for (std::size_t j = 0; j < count; ++j)
			{
				const RealT scaledX = alpha * x[j * incX];
				const RealT* const __restrict colPtr = A + j * outerStride;
				if (innerStride == 1 && incY == 1)
				{
					ScaledMultiplyAddEqual(y, colPtr, scaledX, runLength);
				}
				else
				{
					ScaledMultiplyAddEqual(y, colPtr, scaledX, runLength, incY, innerStride);
				}
			}
		}

		template<typename RealT>
		SIMD_ALWAYS_INLINE constexpr void GemvDot(RealT* const __restrict y, const std::size_t incY, const RealT* const __restrict A, const RealT* const __restrict x, const std::size_t incX,
							   const RealT alpha, const RealT beta, const std::size_t numResults, const std::size_t dotLength, const std::size_t outerStride,
							   const std::size_t innerStride = 1) noexcept
		{
			for (std::size_t i = 0; i < numResults; ++i)
			{
				const RealT* const __restrict rowPtr = A + i * outerStride;
				const RealT prod = Dot(rowPtr, innerStride, x, incX, dotLength);
				if (la::IsEqual(beta, RealT { 0 }))
					y[i * incY] = alpha * prod;
				else
					y[i * incY] = beta * y[i * incY] + alpha * prod;
			}
		}

		[[nodiscard]] consteval std::size_t PairwiseFoldLevels(const std::size_t n) noexcept
		{
			std::size_t levels = 0;
			for (std::size_t reach = 1; reach < n; reach <<= std::size_t { 1 })
				++levels;
			return levels;
		}

		template<std::size_t RunLength, std::size_t Count, std::size_t LeadingDimension, std::floating_point RealT>
			requires (RunLength >= simd::LaneCount<RealT>() && Count > 0)
		SIMD_ALWAYS_INLINE void GemvAxpyStatic(RealT* const __restrict y, const RealT* const __restrict A, const RealT* const __restrict x, const RealT alpha, const RealT beta) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			constexpr std::size_t rows = (RunLength + lanes - 1) / lanes;
			constexpr std::size_t tailLanes = RunLength % lanes;
			constexpr std::size_t tileHeight = rows < 8 ? rows : 8;
			constexpr std::size_t tiles = (rows + tileHeight - 1) / tileHeight;
			constexpr std::size_t targetChains = 8 / tileHeight;
			constexpr std::size_t chains = targetChains > Count ? Count : targetChains;

			la::For<tiles>(
				[&](const auto t) SIMD_NOEXCEPT_ALWAYS_INLINE
				{
					constexpr std::size_t firstRow = decltype(t)::value * tileHeight;
					constexpr std::size_t height = (rows - firstRow) < tileHeight ? (rows - firstRow) : tileHeight;
					constexpr std::size_t r = firstRow * lanes;

					simd::Pack<RealT> acc[chains][height];
					const auto vBeta = simd::Pack<RealT>::Broadcast(beta);
					const bool zeroBeta = la::IsEqual(beta, RealT { 0 });
					la::For<height>(
						[&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE
						{
							constexpr bool masked = tailLanes != 0 && firstRow + decltype(k)::value == rows - 1;
							if (zeroBeta)
								acc[0][k] = simd::Pack<RealT>::Zero();
							else if constexpr (masked)
								acc[0][k] = vBeta * simd::LoadPartial<RealT>(y + r + k * lanes, tailLanes);
							else
								acc[0][k] = vBeta * simd::LoadUnaligned<RealT>(y + r + k * lanes);
						});
					la::For<chains - 1>(
						[&](const auto j) SIMD_NOEXCEPT_ALWAYS_INLINE
						{
							la::For<height>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { acc[j + 1][k] = simd::Pack<RealT>::Zero(); });
						});

					std::size_t c = 0;
					for (; c + chains <= Count; c += chains)
					{
						la::For<chains>(
							[&](const auto j) SIMD_NOEXCEPT_ALWAYS_INLINE
							{
								const auto vX = simd::Pack<RealT>::Broadcast(alpha * x[c + j]);
								const auto* const run = A + (c + j) * LeadingDimension + r;
								la::For<height>(
									[&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE
									{
										constexpr bool masked = tailLanes != 0 && firstRow + decltype(k)::value == rows - 1;
										if constexpr (masked)
											acc[j][k] = simd::Fma(simd::LoadPartial<RealT>(run + k * lanes, tailLanes), vX, acc[j][k]);
										else
											acc[j][k] = simd::Fma(simd::LoadUnaligned<RealT>(run + k * lanes), vX, acc[j][k]);
									});
							});
					}
					for (; c < Count; ++c)
					{
						const auto vX = simd::Pack<RealT>::Broadcast(alpha * x[c]);
						const auto* const run = A + c * LeadingDimension + r;
						la::For<height>(
							[&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE
							{
								constexpr bool masked = tailLanes != 0 && firstRow + decltype(k)::value == rows - 1;
								if constexpr (masked)
									acc[0][k] = simd::Fma(simd::LoadPartial<RealT>(run + k * lanes, tailLanes), vX, acc[0][k]);
								else
									acc[0][k] = simd::Fma(simd::LoadUnaligned<RealT>(run + k * lanes), vX, acc[0][k]);
							});
					}

					la::For<PairwiseFoldLevels(chains)>(
						[&](const auto level) SIMD_NOEXCEPT_ALWAYS_INLINE
						{
							constexpr std::size_t reach = std::size_t { 1 } << decltype(level)::value;
							la::For<chains>(
								[&](const auto j) SIMD_NOEXCEPT_ALWAYS_INLINE
								{
									if constexpr (decltype(j)::value % (2 * reach) == 0 && decltype(j)::value + reach < chains)
									{
										la::For<height>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { acc[j][k] += acc[j + reach][k]; });
									}
								});
						});
					la::For<height>(
						[&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE
						{
							constexpr bool masked = tailLanes != 0 && firstRow + decltype(k)::value == rows - 1;
							if constexpr (masked)
								simd::StorePartial(y + r + k * lanes, acc[0][k], tailLanes);
							else
								simd::StoreUnaligned(y + r + k * lanes, acc[0][k]);
						});
				});
		}

		template<std::size_t TileHeight, std::size_t Chains, std::floating_point RealT>
			requires (TileHeight > 0 && Chains > 0)
		SIMD_ALWAYS_INLINE void GemvAxpyTile(RealT* const __restrict y, const RealT* const __restrict A, const RealT* const __restrict x, const RealT alpha, const RealT beta,
											const std::size_t count, const std::size_t leadingDimension) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			simd::Pack<RealT> acc[Chains][TileHeight];
			if (la::IsEqual(beta, RealT { 0 }))
				la::For<TileHeight>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { acc[0][k] = simd::Pack<RealT>::Zero(); });
			else
			{
				const auto vBeta = simd::Pack<RealT>::Broadcast(beta);
				la::For<TileHeight>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { acc[0][k] = vBeta * simd::LoadUnaligned<RealT>(y + k * lanes); });
			}
			la::For<Chains - 1>(
				[&](const auto j) SIMD_NOEXCEPT_ALWAYS_INLINE
				{
					la::For<TileHeight>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { acc[j + 1][k] = simd::Pack<RealT>::Zero(); });
				});

			const bool doPrefetch = (count * leadingDimension * sizeof(RealT) > std::size_t { 524288 });
			std::size_t c = 0;
			for (; c + Chains <= count; c += Chains)
			{
#if !SIMD_HAS_AVX512F
				if constexpr (TileHeight >= 4)
					if (doPrefetch)
						__builtin_prefetch(A + (c + Chains + 4) * leadingDimension, 0, 1);
#endif
				la::For<Chains>(
					[&](const auto j) SIMD_NOEXCEPT_ALWAYS_INLINE
					{
						const auto vX = simd::Pack<RealT>::Broadcast(alpha * x[c + j]);
						const auto* const run = A + (c + j) * leadingDimension;
						la::For<TileHeight>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { acc[j][k] = simd::Fma(simd::LoadUnaligned<RealT>(run + k * lanes), vX, acc[j][k]); });
					});
			}
			for (; c < count; ++c)
			{
				const auto vX = simd::Pack<RealT>::Broadcast(alpha * x[c]);
				const auto* const run = A + c * leadingDimension;
				la::For<TileHeight>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { acc[0][k] = simd::Fma(simd::LoadUnaligned<RealT>(run + k * lanes), vX, acc[0][k]); });
			}

			la::For<PairwiseFoldLevels(Chains)>(
				[&](const auto level) SIMD_NOEXCEPT_ALWAYS_INLINE
				{
					constexpr std::size_t reach = std::size_t { 1 } << decltype(level)::value;
					la::For<Chains>(
						[&](const auto j) SIMD_NOEXCEPT_ALWAYS_INLINE
						{
							if constexpr (decltype(j)::value % (2 * reach) == 0 && decltype(j)::value + reach < Chains)
							{
								la::For<TileHeight>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { acc[j][k] += acc[j + reach][k]; });
							}
						});
				});
			la::For<TileHeight>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { simd::StoreUnaligned(y + k * lanes, acc[0][k]); });
		}

		template<std::size_t Chains, std::floating_point RealT>
			requires (Chains > 0)
		SIMD_ALWAYS_INLINE void GemvAxpyMaskedRow(RealT* const __restrict y, const RealT* const __restrict A, const RealT* const __restrict x, const RealT alpha, const RealT beta,
												 const std::size_t count, const std::size_t leadingDimension, const std::size_t validLanes) noexcept
		{
			simd::Pack<RealT> acc[Chains];
			if (la::IsEqual(beta, RealT { 0 }))
				acc[0] = simd::Pack<RealT>::Zero();
			else
				acc[0] = simd::Pack<RealT>::Broadcast(beta) * simd::LoadPartial<RealT>(y, validLanes);
			la::For<Chains - 1>([&](const auto j) SIMD_NOEXCEPT_ALWAYS_INLINE { acc[j + 1] = simd::Pack<RealT>::Zero(); });

			std::size_t c = 0;
			for (; c + Chains <= count; c += Chains)
			{
				la::For<Chains>(
					[&](const auto j) SIMD_NOEXCEPT_ALWAYS_INLINE
					{
						acc[j] = simd::Fma(simd::LoadPartial<RealT>(A + (c + j) * leadingDimension, validLanes), simd::Pack<RealT>::Broadcast(alpha * x[c + j]), acc[j]);
					});
			}
			for (; c < count; ++c)
				acc[0] = simd::Fma(simd::LoadPartial<RealT>(A + c * leadingDimension, validLanes), simd::Pack<RealT>::Broadcast(alpha * x[c]), acc[0]);

			la::For<PairwiseFoldLevels(Chains)>(
				[&](const auto level) SIMD_NOEXCEPT_ALWAYS_INLINE
				{
					constexpr std::size_t reach = std::size_t { 1 } << decltype(level)::value;
					la::For<Chains>(
						[&](const auto j) SIMD_NOEXCEPT_ALWAYS_INLINE
						{
							if constexpr (decltype(j)::value % (2 * reach) == 0 && decltype(j)::value + reach < Chains)
								acc[j] += acc[j + reach];
						});
				});
			simd::StorePartial(y, acc[0], validLanes);
		}

		template<std::floating_point RealT>
		SIMD_ALWAYS_INLINE void GemvAxpyDynamic(RealT* const __restrict y, const RealT* const __restrict A, const RealT* const __restrict x, const RealT alpha, const RealT beta,
												const std::size_t runLength, const std::size_t count, const std::size_t leadingDimension) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
#if !SIMD_HAS_AVX512F
			if (count >= 512u && runLength >= 8 * lanes)
			{
				if (la::IsEqual(beta, RealT { 0 }))
				{
					const auto vZero = simd::Pack<RealT>::Zero();
					std::size_t r = 0;
					for (; r + lanes <= runLength; r += lanes)
						simd::StoreUnaligned(y + r, vZero);
					for (; r < runLength; ++r)
						y[r] = RealT { 0 };
				}
				else if (!la::IsEqual(beta, RealT { 1 }))
				{
					const auto vBeta = simd::Pack<RealT>::Broadcast(beta);
					std::size_t r = 0;
					for (; r + lanes <= runLength; r += lanes)
						simd::StoreUnaligned(y + r, vBeta * simd::LoadUnaligned<RealT>(y + r));
					for (; r < runLength; ++r)
						y[r] *= beta;
				}
				constexpr std::size_t blockRows = 2048;
				constexpr std::size_t colStep = 8;
				for (std::size_t rBlock = 0; rBlock < runLength; rBlock += blockRows)
				{
					const std::size_t blockLen = std::min(blockRows, runLength - rBlock);
					RealT* const __restrict yBlk = y + rBlock;
					const RealT* const __restrict aBlk = A + rBlock;
					std::size_t c = 0;
					for (; c + colStep <= count; c += colStep)
					{
						simd::Pack<RealT> vx[colStep];
						const RealT* a[colStep];
						la::For<colStep>(
							[&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE
							{
								constexpr std::size_t j = decltype(k)::value;
								vx[j] = simd::Pack<RealT>::Broadcast(alpha * x[c + j]);
								a[j] = aBlk + (c + j) * leadingDimension;
							});
						std::size_t r = 0;
						for (; r + lanes <= blockLen; r += lanes)
						{
							simd::Pack<RealT> acc[4];
							la::For<4>(
								[&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE
								{
									constexpr std::size_t j = decltype(k)::value;
									acc[j] = simd::Fma(simd::LoadUnaligned<RealT>(a[2 * j + 1] + r), vx[2 * j + 1], simd::LoadUnaligned<RealT>(a[2 * j] + r) * vx[2 * j]);
								});
							simd::StoreUnaligned(yBlk + r, simd::LoadUnaligned<RealT>(yBlk + r) + ((acc[0] + acc[1]) + (acc[2] + acc[3])));
						}
						for (; r < blockLen; ++r)
						{
							RealT sum = RealT { 0 };
							la::For<colStep>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { sum += (alpha * x[c + decltype(k)::value]) * a[decltype(k)::value][r]; });
							yBlk[r] += sum;
						}
					}
					for (; c < count; ++c)
					{
						const auto vx = simd::Pack<RealT>::Broadcast(alpha * x[c]);
						const RealT* const __restrict a0 = aBlk + c * leadingDimension;
						std::size_t r = 0;
						for (; r + lanes <= blockLen; r += lanes)
							simd::StoreUnaligned(yBlk + r, simd::Fma(simd::LoadUnaligned<RealT>(a0 + r), vx, simd::LoadUnaligned<RealT>(yBlk + r)));
						for (; r < blockLen; ++r)
							yBlk[r] += (alpha * x[c]) * a0[r];
					}
				}
				return;
			}
#endif
			std::size_t r = 0;
			for (; r + 8 * lanes <= runLength; r += 8 * lanes)
				GemvAxpyTile<8, 1>(y + r, A + r, x, alpha, beta, count, leadingDimension);
			if (r + 4 * lanes <= runLength)
			{
				GemvAxpyTile<4, 2>(y + r, A + r, x, alpha, beta, count, leadingDimension);
				r += 4 * lanes;
			}
			if (r + 2 * lanes <= runLength)
			{
				GemvAxpyTile<2, 4>(y + r, A + r, x, alpha, beta, count, leadingDimension);
				r += 2 * lanes;
			}
			if (r + lanes <= runLength)
			{
				GemvAxpyTile<1, 8>(y + r, A + r, x, alpha, beta, count, leadingDimension);
				r += lanes;
			}
			if (r < runLength)
				GemvAxpyMaskedRow<8>(y + r, A + r, x, alpha, beta, count, leadingDimension, runLength - r);
		}
	}	 // namespace detail

	template<MatrixOperation OpM = MatrixOperation::NoOp>
	SIMD_ALWAYS_INLINE constexpr void Dot(IsVector auto&& y, const IsMatrix auto& A, const IsVector auto& x, const std::decay_t<decltype(y.Data()[0])> alpha = 1,
					   const std::decay_t<decltype(y.Data()[0])> beta = 0) noexcept
	{
		static_assert(IsHostObject<decltype(y)> && IsHostObject<decltype(A)> && IsHostObject<decltype(x)>);

		const std::size_t nRows = A.Rows();
		const std::size_t nCols = A.Cols();
		if constexpr (OpM == MatrixOperation::NoOp)
		{
			assert(y.Size() == nRows);
			assert(x.Size() == nCols);
		}
		else
		{
			assert(y.Size() == nCols);
			assert(x.Size() == nRows);
		}

		if (nRows == 0 || nCols == 0)
			return;

		constexpr bool isRowMajor = IsRowWiseMatrix<std::decay_t<decltype(A)>>;
		if constexpr (isRowMajor == (OpM == MatrixOperation::NoOp))
		{
			const std::size_t numResults = (OpM == MatrixOperation::NoOp) ? nRows : nCols;
			const std::size_t dotLength = (OpM == MatrixOperation::NoOp) ? nCols : nRows;
			const std::size_t outerStride = isRowMajor ? A.RowStride() : A.ColStride();
			const std::size_t innerStride = isRowMajor ? A.ColStride() : A.RowStride();
			detail::GemvDot(y.Data(), y.Stride(), A.Data(), x.Data(), x.Stride(), alpha, beta, numResults, dotLength, outerStride, innerStride);
		}
		else
		{
			const std::size_t runLength = (OpM == MatrixOperation::NoOp) ? nRows : nCols;
			const std::size_t count = (OpM == MatrixOperation::NoOp) ? nCols : nRows;
			const std::size_t outerStride = isRowMajor ? A.RowStride() : A.ColStride();
			const std::size_t innerStride = isRowMajor ? A.ColStride() : A.RowStride();
			using RealT = std::decay_t<decltype(y.Data()[0])>;
			if (!std::is_constant_evaluated() && std::floating_point<RealT> && simd::LaneCount<RealT>() > 1 && y.Stride() == 1 && x.Stride() == 1 && innerStride == 1 &&
				runLength >= simd::LaneCount<RealT>())
			{
				detail::GemvAxpyDynamic(y.Data(), A.Data(), x.Data(), alpha, beta, runLength, count, outerStride);
			}
			else
			{
				detail::GemvAxpy(y.Data(), y.Stride(), A.Data(), x.Data(), x.Stride(), alpha, beta, runLength, count, outerStride, innerStride);
			}
		}
	}
}	 // namespace la::host::kernel
