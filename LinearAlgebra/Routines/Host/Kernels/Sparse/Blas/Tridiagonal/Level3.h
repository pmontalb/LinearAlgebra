#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Sparse/Blas/Tridiagonal/Level2.h"
#include <Simd.h>
#include "Utilities/Assert.h"
#include "Utilities/CompileTimeFor.h"

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace la::host::kernel
{
	namespace detail
	{
		template<std::floating_point RealT, std::size_t BlockSize>
		LA_ALWAYS_INLINE constexpr void MultiplyEqualScalar(const std::array<RealT* __restrict, BlockSize>& cols, const RealT* const __restrict lower, const RealT* const __restrict diag,
										   const RealT* const __restrict upper, const std::size_t M) noexcept
		{
			std::array<RealT, BlockSize> xim1 {};
			std::array<RealT, BlockSize> xi {};

			la::For<BlockSize>(
				[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
				{
					xim1[k] = cols[k][0];
					xi[k] = cols[k][1];
				});

			{
				const auto d = diag[0];
				const auto u = upper[0];
				la::For<BlockSize>([&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE { cols[k][0] = d * xim1[k] + u * xi[k]; });
			}

			for (std::size_t i = 1; i < M - 1; ++i)
			{
				const auto l = lower[i];
				const auto d = diag[i];
				const auto u = upper[i];

				std::array<RealT, BlockSize> xip1 {};
				la::For<BlockSize>(
					[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
					{
						xip1[k] = cols[k][i + 1];
						cols[k][i] = l * xim1[k] + d * xi[k] + u * xip1[k];
						xim1[k] = xi[k];
						xi[k] = xip1[k];
					});
			}

			{
				const auto l = lower[M - 1];
				const auto d = diag[M - 1];
				la::For<BlockSize>([&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE { cols[k][M - 1] = l * xim1[k] + d * xi[k]; });
			}
		}

		template<std::floating_point RealT, std::size_t BlockSize>
		LA_ALWAYS_INLINE void MultiplyEqualVectorized(const std::array<RealT* __restrict, BlockSize>& cols, const RealT* const __restrict lower, const RealT* const __restrict diag,
											const RealT* const __restrict upper, const std::size_t M) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			std::array<RealT, BlockSize> x0 {};
			std::array<RealT, BlockSize> y0New {};
			la::For<BlockSize>(
				[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
				{
					x0[k] = cols[k][0];
					y0New[k] = diag[0] * x0[k] + upper[0] * cols[k][1];
				});

			std::size_t i = 1;
			auto xim1 = x0;

			if (1 + lanes <= M - 1)
			{
				std::array<simd::Pack<RealT>, BlockSize> rPrev {};
				{
					const auto l = simd::LoadUnaligned<RealT>(lower + 1);
					const auto d = simd::LoadUnaligned<RealT>(diag + 1);
					const auto u = simd::LoadUnaligned<RealT>(upper + 1);
					la::For<BlockSize>(
						[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
						{
							rPrev[k] = l * simd::LoadUnaligned<RealT>(cols[k]);
							rPrev[k] = simd::Fma(d, simd::LoadUnaligned<RealT>(cols[k] + 1), rPrev[k]);
							rPrev[k] = simd::Fma(u, simd::LoadUnaligned<RealT>(cols[k] + 2), rPrev[k]);
						});
				}
				la::For<BlockSize>([&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE { cols[k][0] = y0New[k]; });

				static constexpr std::size_t nBlockUnrolls = 2;
				for (i = 1 + lanes; i + nBlockUnrolls * lanes <= M - 1; i += nBlockUnrolls * lanes)
				{
					std::array<std::array<simd::Pack<RealT>, BlockSize>, nBlockUnrolls> r {};
					la::For<nBlockUnrolls>(
						[&](const auto n) LA_NOEXCEPT_ALWAYS_INLINE
						{
							const auto l = simd::LoadUnaligned<RealT>(lower + i + n * lanes);
							const auto d = simd::LoadUnaligned<RealT>(diag + i + n * lanes);
							const auto u = simd::LoadUnaligned<RealT>(upper + i + n * lanes);
							la::For<BlockSize>(
								[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
								{
									r[n][k] = l * simd::LoadUnaligned<RealT>(cols[k] + i + n * lanes - 1);
									r[n][k] = simd::Fma(d, simd::LoadUnaligned<RealT>(cols[k] + i + n * lanes), r[n][k]);
									r[n][k] = simd::Fma(u, simd::LoadUnaligned<RealT>(cols[k] + i + n * lanes + 1), r[n][k]);
								});
						});
					la::For<BlockSize>([&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE { simd::StoreUnaligned(cols[k] + i - lanes, rPrev[k]); });
					la::For<nBlockUnrolls - 1>(
						[&](const auto n) LA_NOEXCEPT_ALWAYS_INLINE { la::For<BlockSize>([&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE { simd::StoreUnaligned(cols[k] + i + n * lanes, r[n][k]); }); });
					la::For<BlockSize>([&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE { rPrev[k] = r[nBlockUnrolls - 1][k]; });
				}

				for (; i + lanes <= M - 1; i += lanes)
				{
					const auto l = simd::LoadUnaligned<RealT>(lower + i);
					const auto d = simd::LoadUnaligned<RealT>(diag + i);
					const auto u = simd::LoadUnaligned<RealT>(upper + i);
					std::array<simd::Pack<RealT>, BlockSize> r {};
					la::For<BlockSize>(
						[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
						{
							r[k] = l * simd::LoadUnaligned<RealT>(cols[k] + i - 1);
							r[k] = simd::Fma(d, simd::LoadUnaligned<RealT>(cols[k] + i), r[k]);
							r[k] = simd::Fma(u, simd::LoadUnaligned<RealT>(cols[k] + i + 1), r[k]);
						});
					la::For<BlockSize>(
						[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
						{
							simd::StoreUnaligned(cols[k] + i - lanes, rPrev[k]);
							rPrev[k] = r[k];
						});
				}

				la::For<BlockSize>(
					[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
					{
						xim1[k] = cols[k][i - 1];
						simd::StoreUnaligned(cols[k] + i - lanes, rPrev[k]);
					});
			}
			else
				la::For<BlockSize>([&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE { cols[k][0] = y0New[k]; });

			for (; i < M - 1; ++i)
			{
				la::For<BlockSize>(
					[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
					{
						const auto xi = cols[k][i];
						cols[k][i] = lower[i] * xim1[k] + diag[i] * xi + upper[i] * cols[k][i + 1];
						xim1[k] = xi;
					});
			}
			la::For<BlockSize>([&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE { cols[k][M - 1] = lower[M - 1] * xim1[k] + diag[M - 1] * cols[k][M - 1]; });
		}

		inline constexpr std::size_t multiplyEqualColumnBlockSize = 4;

		template<bool Add = false, std::floating_point RealT, std::size_t BlockSize>
		LA_ALWAYS_INLINE constexpr void MultiplyScalar(const std::array<RealT* __restrict, BlockSize>& outCols, const std::array<const RealT* __restrict, BlockSize>& cols,
									  const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper, const std::size_t M) noexcept
		{
			{
				const auto d = diag[0];
				const auto u = upper[0];
				la::For<BlockSize>(
					[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
					{
						if constexpr (Add)
							outCols[k][0] += d * cols[k][0] + u * cols[k][1];
						else
							outCols[k][0] = d * cols[k][0] + u * cols[k][1];
					});
			}

			for (std::size_t i = 1; i < M - 1; ++i)
			{
				const auto l = lower[i];
				const auto d = diag[i];
				const auto u = upper[i];
				la::For<BlockSize>(
					[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
					{
						if constexpr (Add)
							outCols[k][i] += l * cols[k][i - 1] + d * cols[k][i] + u * cols[k][i + 1];
						else
							outCols[k][i] = l * cols[k][i - 1] + d * cols[k][i] + u * cols[k][i + 1];
					});
			}

			{
				const auto l = lower[M - 1];
				const auto d = diag[M - 1];
				la::For<BlockSize>(
					[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
					{
						if constexpr (Add)
							outCols[k][M - 1] += l * cols[k][M - 2] + d * cols[k][M - 1];
						else
							outCols[k][M - 1] = l * cols[k][M - 2] + d * cols[k][M - 1];
					});
			}
		}

		template<bool Add = false, std::floating_point RealT, std::size_t BlockSize>
		LA_ALWAYS_INLINE void MultiplyVectorized(const std::array<RealT* __restrict, BlockSize>& outCols, const std::array<const RealT* __restrict, BlockSize>& cols,
									   const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper, const std::size_t M) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			{
				const auto d = diag[0];
				const auto u = upper[0];
				la::For<BlockSize>(
					[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
					{
						if constexpr (Add)
							outCols[k][0] += d * cols[k][0] + u * cols[k][1];
						else
							outCols[k][0] = d * cols[k][0] + u * cols[k][1];
					});
			}

			std::size_t i = 1;
			static constexpr std::size_t nBlockUnrolls = 2;
			for (; i + nBlockUnrolls * lanes <= M - 1; i += nBlockUnrolls * lanes)
			{
				la::For<nBlockUnrolls>(
					[&](const auto n) LA_NOEXCEPT_ALWAYS_INLINE
					{
						const auto l = simd::LoadUnaligned<RealT>(lower + i + n * lanes);
						const auto d = simd::LoadUnaligned<RealT>(diag + i + n * lanes);
						const auto u = simd::LoadUnaligned<RealT>(upper + i + n * lanes);
						la::For<BlockSize>(
							[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
							{
								auto r = l * simd::LoadUnaligned<RealT>(cols[k] + i + n * lanes - 1);
								r = simd::Fma(d, simd::LoadUnaligned<RealT>(cols[k] + i + n * lanes), r);
								r = simd::Fma(u, simd::LoadUnaligned<RealT>(cols[k] + i + n * lanes + 1), r);
								if constexpr (Add)
									r += simd::LoadUnaligned<RealT>(outCols[k] + i + n * lanes);
								simd::StoreUnaligned(outCols[k] + i + n * lanes, r);
							});
					});
			}

			for (; i + lanes <= M - 1; i += lanes)
			{
				const auto l = simd::LoadUnaligned<RealT>(lower + i);
				const auto d = simd::LoadUnaligned<RealT>(diag + i);
				const auto u = simd::LoadUnaligned<RealT>(upper + i);
				la::For<BlockSize>(
					[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
					{
						auto r = l * simd::LoadUnaligned<RealT>(cols[k] + i - 1);
						r = simd::Fma(d, simd::LoadUnaligned<RealT>(cols[k] + i), r);
						r = simd::Fma(u, simd::LoadUnaligned<RealT>(cols[k] + i + 1), r);
						if constexpr (Add)
							r += simd::LoadUnaligned<RealT>(outCols[k] + i);
						simd::StoreUnaligned(outCols[k] + i, r);
					});
			}

			for (; i < M - 1; ++i)
			{
				const auto l = lower[i];
				const auto d = diag[i];
				const auto u = upper[i];
				la::For<BlockSize>(
					[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
					{
						if constexpr (Add)
							outCols[k][i] += l * cols[k][i - 1] + d * cols[k][i] + u * cols[k][i + 1];
						else
							outCols[k][i] = l * cols[k][i - 1] + d * cols[k][i] + u * cols[k][i + 1];
					});
			}

			{
				const auto l = lower[M - 1];
				const auto d = diag[M - 1];
				la::For<BlockSize>(
					[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
					{
						if constexpr (Add)
							outCols[k][M - 1] += l * cols[k][M - 2] + d * cols[k][M - 1];
						else
							outCols[k][M - 1] = l * cols[k][M - 2] + d * cols[k][M - 1];
					});
			}
		}
		inline constexpr std::size_t multiplyColumnBlockSize = 4;

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void MultiplyEqualRowWiseScalar(RealT* const __restrict X, const RealT* const __restrict lower, const RealT* const __restrict diag,
																	const RealT* const __restrict upper, const std::size_t M, const std::size_t nCols, const std::size_t ld) noexcept
		{
			for (std::size_t j = 0; j < nCols; ++j)
			{
				auto xim1 = X[j];
				auto xi = X[ld + j];
				X[j] = diag[0] * xim1 + upper[0] * xi;
				for (std::size_t i = 1; i < M - 1; ++i)
				{
					const auto xip1 = X[(i + 1) * ld + j];
					X[i * ld + j] = lower[i] * xim1 + diag[i] * xi + upper[i] * xip1;
					xim1 = xi;
					xi = xip1;
				}
				X[(M - 1) * ld + j] = lower[M - 1] * xim1 + diag[M - 1] * xi;
			}
		}

		template<bool Add = false, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void MultiplyRowWiseScalar(RealT* const __restrict outX, const RealT* const __restrict X, const RealT* const __restrict lower,
															   const RealT* const __restrict diag, const RealT* const __restrict upper, const std::size_t M,
															   const std::size_t nCols, const std::size_t ldOut, const std::size_t ld) noexcept
		{
			for (std::size_t j = 0; j < nCols; ++j)
			{
				auto xim1 = X[j];
				auto xi = X[ld + j];
				if constexpr (Add)
					outX[j] += diag[0] * xim1 + upper[0] * xi;
				else
					outX[j] = diag[0] * xim1 + upper[0] * xi;
				for (std::size_t i = 1; i < M - 1; ++i)
				{
					const auto xip1 = X[(i + 1) * ld + j];
					if constexpr (Add)
						outX[i * ldOut + j] += lower[i] * xim1 + diag[i] * xi + upper[i] * xip1;
					else
						outX[i * ldOut + j] = lower[i] * xim1 + diag[i] * xi + upper[i] * xip1;
					xim1 = xi;
					xi = xip1;
				}
				if constexpr (Add)
					outX[(M - 1) * ldOut + j] += lower[M - 1] * xim1 + diag[M - 1] * xi;
				else
					outX[(M - 1) * ldOut + j] = lower[M - 1] * xim1 + diag[M - 1] * xi;
			}
		}

		template<bool Add = false, std::size_t nTiles, std::floating_point RealT>
		LA_ALWAYS_INLINE void MultiplyTiles(const auto& rowOut, const auto& rowIn, const RealT* const __restrict lower, const RealT* const __restrict diag,
											  const RealT* const __restrict upper, const std::size_t M) noexcept
		{
			simd::Pack<RealT> xim1[nTiles];
			simd::Pack<RealT> xi[nTiles];
			la::For<nTiles>(
				[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
				{
					xim1[t] = simd::LoadUnaligned<RealT>(rowIn(t, 0));
					xi[t] = simd::LoadUnaligned<RealT>(rowIn(t, 1));
				});

			{
				const auto d = simd::Pack<RealT>::Broadcast(diag[0]);
				const auto u = simd::Pack<RealT>::Broadcast(upper[0]);
				la::For<nTiles>(
					[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
					{
						auto r = simd::Fma(u, xi[t], d * xim1[t]);
						if constexpr (Add)
							r += simd::LoadUnaligned<RealT>(rowOut(t, 0));
						simd::StoreUnaligned(rowOut(t, 0), r);
					});
			}

			for (std::size_t i = 1; i < M - 1; ++i)
			{
				const auto l = simd::Pack<RealT>::Broadcast(lower[i]);
				const auto d = simd::Pack<RealT>::Broadcast(diag[i]);
				const auto u = simd::Pack<RealT>::Broadcast(upper[i]);

				simd::Pack<RealT> xip1[nTiles];
				la::For<nTiles>([&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE { xip1[t] = simd::LoadUnaligned<RealT>(rowIn(t, i + 1)); });
				la::For<nTiles>(
					[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
					{
						auto r = l * xim1[t];
						r = simd::Fma(d, xi[t], r);
						r = simd::Fma(u, xip1[t], r);
						if constexpr (Add)
							r += simd::LoadUnaligned<RealT>(rowOut(t, i));
						simd::StoreUnaligned(rowOut(t, i), r);

						xim1[t] = xi[t];
						xi[t] = xip1[t];
					});
			}

			{
				const auto l = simd::Pack<RealT>::Broadcast(lower[M - 1]);
				const auto d = simd::Pack<RealT>::Broadcast(diag[M - 1]);
				la::For<nTiles>(
					[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
					{
						auto r = simd::Fma(d, xi[t], l * xim1[t]);
						if constexpr (Add)
							r += simd::LoadUnaligned<RealT>(rowOut(t, M - 1));
						simd::StoreUnaligned(rowOut(t, M - 1), r);
					});
			}
		}

		template<std::size_t nTiles, std::floating_point RealT>
		LA_ALWAYS_INLINE void MultiplyEqualRowWiseVectorized(RealT* const __restrict X, const RealT* const __restrict lower, const RealT* const __restrict diag,
																const RealT* const __restrict upper, const std::size_t M, const std::size_t nCols,
																const std::size_t nPaddedCols, const std::size_t ld) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			std::size_t j = 0;
			const auto row = [&](const std::size_t t, const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE -> RealT* { return X + i * ld + j + t * lanes; };
			for (; j + nTiles * lanes <= nPaddedCols; j += nTiles * lanes)
				MultiplyTiles<false, nTiles>(row, row, lower, diag, upper, M);

			for (; j + lanes <= nPaddedCols; j += lanes)
				MultiplyTiles<false, 1>(row, row, lower, diag, upper, M);

			if (j < nCols) [[unlikely]]
				MultiplyEqualRowWiseScalar(X + j, lower, diag, upper, M, nCols - j, ld);
		}

		template<bool Add = false, std::size_t nTiles, std::floating_point RealT>
		LA_ALWAYS_INLINE void MultiplyRowWiseVectorized(RealT* const __restrict outX, const RealT* const __restrict X, const RealT* const __restrict lower,
														   const RealT* const __restrict diag, const RealT* const __restrict upper, const std::size_t M,
														   const std::size_t nCols, const std::size_t nPaddedCols, const std::size_t ldOut, const std::size_t ld) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			std::size_t j = 0;
			const auto rowOut = [&](const std::size_t t, const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE -> RealT* { return outX + i * ldOut + j + t * lanes; };
			const auto rowIn = [&](const std::size_t t, const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE -> const RealT* { return X + i * ld + j + t * lanes; };
			for (; j + nTiles * lanes <= nPaddedCols; j += nTiles * lanes)
				MultiplyTiles<Add, nTiles>(rowOut, rowIn, lower, diag, upper, M);

			for (; j + lanes <= nPaddedCols; j += lanes)
				MultiplyTiles<Add, 1>(rowOut, rowIn, lower, diag, upper, M);

			if (j < nCols) [[unlikely]]
				MultiplyRowWiseScalar<Add>(outX + j, X + j, lower, diag, upper, M, nCols - j, ldOut, ld);
		}

		inline constexpr std::size_t multiplyRowWiseTiles = 3;
	}	 // namespace detail

	template<std::floating_point RealT, std::size_t BlockSize>
	LA_ALWAYS_INLINE constexpr void MultiplyEqual(const std::array<RealT* __restrict, BlockSize>& cols, const RealT* const __restrict lower,
													const RealT* const __restrict diag, const RealT* const __restrict upper, const std::size_t M) noexcept
	{
		LA_ASSUME(M >= 3);

		// LCOV_EXCL_START
		if (std::is_constant_evaluated() || simd::LaneCount<RealT>() == 1)
			detail::MultiplyEqualScalar(cols, lower, diag, upper, M);
		// LCOV_EXCL_STOP
		else
			detail::MultiplyEqualVectorized(cols, lower, diag, upper, M);
	}

	template<bool Add = false, std::floating_point RealT, std::size_t BlockSize>
	LA_ALWAYS_INLINE constexpr void Multiply(const std::array<RealT* __restrict, BlockSize>& outCols, const std::array<const RealT* __restrict, BlockSize>& cols,
											   const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
											   const std::size_t M) noexcept
	{
		LA_ASSUME(M >= 3);

		// LCOV_EXCL_START
		if (std::is_constant_evaluated() || simd::LaneCount<RealT>() == 1)
			detail::MultiplyScalar<Add>(outCols, cols, lower, diag, upper, M);
		// LCOV_EXCL_STOP
		else
			detail::MultiplyVectorized<Add>(outCols, cols, lower, diag, upper, M);
	}

	template<std::size_t nTiles = detail::multiplyRowWiseTiles, std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void MultiplyEqualRowWise(RealT* const __restrict X, const RealT* const __restrict lower, const RealT* const __restrict diag,
														   const RealT* const __restrict upper, const std::size_t M, const std::size_t nCols,
														   const std::size_t nPaddedCols, const std::size_t ld) noexcept
	{
		LA_ASSUME(M >= 3);

		// LCOV_EXCL_START
		if (std::is_constant_evaluated() || simd::LaneCount<RealT>() == 1)
			detail::MultiplyEqualRowWiseScalar(X, lower, diag, upper, M, nCols, ld);
		// LCOV_EXCL_STOP
		else
			detail::MultiplyEqualRowWiseVectorized<nTiles>(X, lower, diag, upper, M, nCols, nPaddedCols, ld);
	}

	template<bool Add = false, std::size_t nTiles = detail::multiplyRowWiseTiles, std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void MultiplyRowWise(RealT* const __restrict outX, const RealT* const __restrict X, const RealT* const __restrict lower,
													  const RealT* const __restrict diag, const RealT* const __restrict upper, const std::size_t M,
													  const std::size_t nCols, const std::size_t nPaddedCols, const std::size_t ldOut, const std::size_t ld) noexcept
	{
		LA_ASSUME(M >= 3);

		// LCOV_EXCL_START
		if (std::is_constant_evaluated() || simd::LaneCount<RealT>() == 1)
			detail::MultiplyRowWiseScalar<Add>(outX, X, lower, diag, upper, M, nCols, ldOut, ld);
		// LCOV_EXCL_STOP
		else
			detail::MultiplyRowWiseVectorized<Add, nTiles>(outX, X, lower, diag, upper, M, nCols, nPaddedCols, ldOut, ld);
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void MultiplyEqual(RealT* const __restrict Y, const std::size_t ldY, const std::size_t ncY, const RealT* const __restrict lower,
								 const RealT* const __restrict diag, const RealT* const __restrict upper, const std::size_t M) noexcept
	{
		LA_ASSUME(M >= 3);
		std::size_t j = 0;
		for (; j + detail::multiplyEqualColumnBlockSize <= ncY; j += detail::multiplyEqualColumnBlockSize)
		{
			std::array<RealT* __restrict, detail::multiplyEqualColumnBlockSize> cols {};
			la::For<detail::multiplyEqualColumnBlockSize>([&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE { cols[k] = Y + (j + k) * ldY; });

			// LCOV_EXCL_START
			if (std::is_constant_evaluated() || simd::LaneCount<RealT>() == 1)
				detail::MultiplyEqualScalar(cols, lower, diag, upper, M);
			// LCOV_EXCL_STOP
			else
				detail::MultiplyEqualVectorized(cols, lower, diag, upper, M);
		}

		for (; j < ncY; ++j)
		{
			std::array<RealT* __restrict, 1> col { Y + j * ldY };
			// LCOV_EXCL_START
			if (std::is_constant_evaluated() || simd::LaneCount<RealT>() == 1)
				detail::MultiplyEqualScalar(col, lower, diag, upper, M);
			// LCOV_EXCL_STOP
			else
				detail::MultiplyEqualVectorized(col, lower, diag, upper, M);
		}
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void Multiply(RealT* const __restrict Out, const std::size_t ldOut, const RealT* const __restrict Y, const std::size_t ldY, const std::size_t ncY,
							const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper, const std::size_t M) noexcept
	{
		LA_ASSUME(M >= 3);
		std::size_t j = 0;
		for (; j + detail::multiplyEqualColumnBlockSize <= ncY; j += detail::multiplyEqualColumnBlockSize)
		{
			std::array<RealT* __restrict, detail::multiplyEqualColumnBlockSize> outCols {};
			std::array<const RealT* __restrict, detail::multiplyEqualColumnBlockSize> cols {};
			la::For<detail::multiplyEqualColumnBlockSize>(
				[&](const auto k) LA_NOEXCEPT_ALWAYS_INLINE
				{
					outCols[k] = Out + (j + k) * ldOut;
					cols[k] = Y + (j + k) * ldY;
				});

			// LCOV_EXCL_START
			if (std::is_constant_evaluated() || simd::LaneCount<RealT>() == 1)
				detail::MultiplyScalar(outCols, cols, lower, diag, upper, M);
			// LCOV_EXCL_STOP
			else
				detail::MultiplyVectorized(outCols, cols, lower, diag, upper, M);
		}

		for (; j < ncY; ++j)
		{
			std::array<RealT* __restrict, 1> outCol { Out + j * ldOut };
			std::array<const RealT* __restrict, 1> col { Y + j * ldY };
			// LCOV_EXCL_START
			if (std::is_constant_evaluated() || simd::LaneCount<RealT>() == 1)
				detail::MultiplyScalar(outCol, col, lower, diag, upper, M);
			// LCOV_EXCL_STOP
			else
				detail::MultiplyVectorized(outCol, col, lower, diag, upper, M);
		}
	}

	template<typename RealT>
	LA_ALWAYS_INLINE void TridiagonalMultiply(RealT* const __restrict A, const std::size_t ldA, const RealT* const __restrict lower, const RealT* const __restrict diag,
											  const RealT* const __restrict upper, const RealT* const __restrict C, const std::size_t ldC, const std::size_t nRows,
											  const std::size_t nCols, const MatrixOperation opB, const RealT alpha, const RealT beta) noexcept
	{
		LA_ASSUME(A != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(C != nullptr);
		LA_ASSUME(nRows >= 3);
		LA_ASSUME(nCols > 0);

		for (std::size_t j = 0; j < nCols; ++j)
			TridiagonalDot(A + j * ldA, lower, diag, upper, C + j * ldC, nRows, opB, alpha, beta);
	}
}	 // namespace la::host::kernel
