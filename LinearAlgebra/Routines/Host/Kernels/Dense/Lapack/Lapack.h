#pragma once

#include "Utilities/Assert.h"
#include "Dense/Enums/DiagonalType.h"
#include "Dense/Enums/MatrixLayout.h"
#include "Dense/Enums/MatrixOperation.h"
#include "Dense/Enums/TriangularMatrixType.h"
#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Routines/Host/Kernels/Dense/Blas/Level2.h"
#include <Simd.h>
#include "Utilities/Compare.h"
#include "Utilities/CompileTimeFor.h"
#include "Utilities/Sentinel.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace la::host::kernel
{
	template<std::floating_point RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT InfinityNorm(const RealT* const __restrict x, const std::size_t count) noexcept
	{
		LA_ASSUME(count > 0);
		if (!std::is_constant_evaluated())
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			if (count < lanes)
				return simd::detail::SubWidthAbsMax(x, count);
#if SIMD_HAS_AVX512F
			if constexpr (lanes >= 8)
			{
				if (count < 4 * lanes)
					return simd::detail::HalfWidthReduceAbsMax<RealT, 1>(x, count);
				return simd::ReduceAbsMax<RealT, 4>(x, count);
			}
#endif
			if (count < 4 * lanes)
				return simd::ReduceAbsMax<RealT, 1>(x, count);
			return simd::ReduceAbsMax<RealT, 4>(x, count);
		}

		// LCOV_EXCL_START
		RealT norm = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
			norm = std::max(norm, std::abs(x[i]));
		return norm;
		// LCOV_EXCL_STOP
	}

	template<std::floating_point RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT InfinityNorm(const RealT* const __restrict x, const std::size_t count, const std::size_t incX) noexcept
	{
		LA_ASSUME(count > 0);
		LA_ASSUME(incX > 1);
		RealT norm = RealT { 0 };
		for (std::size_t i = 0; i < count; ++i)
			norm = std::max(norm, std::abs(x[i * incX]));
		return norm;
	}

	namespace detail
	{
		template<DiagonalType D, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void LowerSolve(RealT* const __restrict x, const RealT* const __restrict a, const std::size_t n, const std::size_t ld) noexcept
		{
			for (std::size_t k = 0; k < n; ++k)
			{
				const RealT* const ak = a + k * ld;
				if constexpr (D == DiagonalType::NonUnit)
					x[k] /= ak[k];
				if (n - k - 1 > 0)
					ScaledMultiplyAddEqual(x + k + 1, ak + k + 1, -x[k], n - k - 1);
			}
		}

		template<DiagonalType D, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void LowerTransposeSolve(RealT* const __restrict x, const RealT* const __restrict a, const std::size_t n, const std::size_t ld) noexcept
		{
			for (std::size_t k = n; k-- > 0;)
			{
				const RealT* const ak = a + k * ld;
				if (n - k - 1 > 0)
					x[k] -= Dot(ak + k + 1, x + k + 1, n - k - 1);
				if constexpr (D == DiagonalType::NonUnit)
					x[k] /= ak[k];
			}
		}

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void UpperSolve(RealT* const __restrict x, const RealT* const __restrict a, const std::size_t n, const std::size_t ld) noexcept
		{
			for (std::size_t k = n; k-- > 0;)
			{
				const RealT* const ak = a + k * ld;
				x[k] /= ak[k];
				if (k > 0)
					ScaledMultiplyAddEqual(x, ak, -x[k], k);
			}
		}

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void UpperTransposeSolve(RealT* const __restrict x, const RealT* const __restrict a, const std::size_t n, const std::size_t ld) noexcept
		{
			for (std::size_t k = 0; k < n; ++k)
			{
				const RealT* const ak = a + k * ld;
				const RealT dot = (k > 0) ? Dot(ak, x, k) : RealT { 0 };
				x[k] = (x[k] - dot) / ak[k];
			}
		}

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void ApplyReflector(RealT* const __restrict x, const RealT* const __restrict v, const RealT tau, const std::size_t k, const std::size_t n) noexcept
		{
			const std::size_t nBelow = n - k - 1;
			const RealT dot = (nBelow > 0) ? Dot(v + k + 1, x + k + 1, nBelow) : RealT { 0 };
			const RealT w = tau * (x[k] + dot);
			x[k] -= w;
			if (nBelow > 0)
				ScaledMultiplyAddEqual(x + k + 1, v + k + 1, -w, nBelow);
		}

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void ApplyRowReflector(RealT* const __restrict x, const RealT* const __restrict a, const RealT tau, const std::size_t k, const std::size_t n,
									   const std::size_t ld) noexcept
		{
			RealT projection = x[k];
			for (std::size_t j = k + 1; j < n; ++j)
				projection += a[j * ld + k] * x[j];

			const RealT w = tau * projection;
			x[k] -= w;
			for (std::size_t j = k + 1; j < n; ++j)
				x[j] -= w * a[j * ld + k];
		}

		template<std::size_t Cols, std::floating_point RealT>
		LA_ALWAYS_INLINE void PluUpdateCols(RealT* const __restrict a, const RealT* const __restrict ak, const std::size_t k, const std::size_t j, const std::size_t ld,
											  const std::size_t nBelow) noexcept
		{
			RealT* col[Cols];
			RealT scale[Cols];
			la::For<Cols>(
				[&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE
				{
					col[c] = a + (j + decltype(c)::value) * ld;
					scale[c] = -col[c][k];
				});
			const RealT* const __restrict akTail = ak + k + 1;
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			simd::Pack<RealT> vScale[Cols];
			la::For<Cols>([&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE { vScale[c] = simd::Pack<RealT>::Broadcast(scale[c]); });
			std::size_t i = 0;
			for (; i + lanes <= nBelow; i += lanes)
			{
				const auto vak = simd::LoadUnaligned<RealT>(akTail + i);
				la::For<Cols>(
					[&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE
					{
						RealT* const dst = col[c] + k + 1 + i;
						simd::StoreUnaligned(dst, simd::Fma(vScale[c], vak, simd::LoadUnaligned<RealT>(dst)));
					});
			}
			for (; i < nBelow; ++i)
			{
				const RealT aki = akTail[i];
				la::For<Cols>([&](const auto c) LA_NOEXCEPT_ALWAYS_INLINE { col[c][k + 1 + i] += scale[c] * aki; });
			}
		}

#if !SIMD_HAS_AVX512F
		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void PluGemmSubPanel(RealT* const __restrict a22, const RealT* const __restrict l21, const RealT* const __restrict u12, const std::size_t rem,
												const std::size_t jb, const std::size_t ld) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			constexpr std::size_t mc = 128;
			constexpr std::size_t nbMax = 32;
			RealT packA[mc * nbMax];
			RealT packB[4 * nbMax];

			for (std::size_t rBlock = 0; rBlock < rem; rBlock += mc)
			{
				const std::size_t mLen = std::min(mc, rem - rBlock);
				for (std::size_t k = 0; k < jb; ++k)
				{
					const RealT* const src = l21 + k * ld + rBlock;
					RealT* const dst = packA + k * mLen;
					std::size_t r = 0;
					for (; r + lanes <= mLen; r += lanes)
						simd::StoreUnaligned(dst + r, simd::LoadUnaligned<RealT>(src + r));
					for (; r < mLen; ++r)
						dst[r] = src[r];
				}

				std::size_t c = 0;
				for (; c + 4 <= rem; c += 4)
				{
					const RealT* const uCols[4] = { u12 + c * ld, u12 + (c + 1) * ld, u12 + (c + 2) * ld, u12 + (c + 3) * ld };
					for (std::size_t k = 0; k < jb; ++k)
					{
						la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { packB[4 * k + decltype(ci)::value] = uCols[decltype(ci)::value][k]; });
					}

					std::size_t r = 0;
					for (; r + 2 * lanes <= mLen; r += 2 * lanes)
					{
						simd::Pack<RealT> cAcc[2][4];
						la::For<2>(
							[&](const auto ri) LA_NOEXCEPT_ALWAYS_INLINE
							{
								la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { cAcc[decltype(ri)::value][decltype(ci)::value] = simd::Pack<RealT>::Zero(); });
							});
						for (std::size_t k = 0; k < jb; ++k)
						{
							const RealT* const aCol = packA + k * mLen + r;
							const RealT* const bRow = packB + 4 * k;
							const auto a0 = simd::LoadUnaligned<RealT>(aCol);
							const auto a1 = simd::LoadUnaligned<RealT>(aCol + lanes);
							la::For<4>(
								[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
								{
									const auto b = simd::Pack<RealT>::Broadcast(bRow[decltype(ci)::value]);
									cAcc[0][decltype(ci)::value] = simd::Fma(a0, b, cAcc[0][decltype(ci)::value]);
									cAcc[1][decltype(ci)::value] = simd::Fma(a1, b, cAcc[1][decltype(ci)::value]);
								});
						}
						la::For<4>(
							[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
							{
								RealT* const dst = a22 + (c + decltype(ci)::value) * ld + rBlock + r;
								simd::StoreUnaligned(dst, simd::LoadUnaligned<RealT>(dst) - cAcc[0][decltype(ci)::value]);
								simd::StoreUnaligned(dst + lanes, simd::LoadUnaligned<RealT>(dst + lanes) - cAcc[1][decltype(ci)::value]);
							});
					}
					for (; r + lanes <= mLen; r += lanes)
					{
						simd::Pack<RealT> cAcc[4];
						la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { cAcc[decltype(ci)::value] = simd::Pack<RealT>::Zero(); });
						for (std::size_t k = 0; k < jb; ++k)
						{
							const auto a0 = simd::LoadUnaligned<RealT>(packA + k * mLen + r);
							const RealT* const bRow = packB + 4 * k;
							la::For<4>(
								[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
								{
									const auto b = simd::Pack<RealT>::Broadcast(bRow[decltype(ci)::value]);
									cAcc[decltype(ci)::value] = simd::Fma(a0, b, cAcc[decltype(ci)::value]);
								});
						}
						la::For<4>(
							[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
							{
								RealT* const dst = a22 + (c + decltype(ci)::value) * ld + rBlock + r;
								simd::StoreUnaligned(dst, simd::LoadUnaligned<RealT>(dst) - cAcc[decltype(ci)::value]);
							});
					}
					for (; r < mLen; ++r)
					{
						for (std::size_t cc = 0; cc < 4; ++cc)
						{
							RealT sum = RealT { 0 };
							for (std::size_t k = 0; k < jb; ++k)
								sum += packA[k * mLen + r] * packB[4 * k + cc];
							a22[(c + cc) * ld + rBlock + r] -= sum;
						}
					}
				}
				for (; c < rem; ++c)
				{
					const RealT* const uCol = u12 + c * ld;
					RealT* const dst = a22 + c * ld + rBlock;
					for (std::size_t r = 0; r < mLen; ++r)
					{
						RealT sum = RealT { 0 };
						for (std::size_t k = 0; k < jb; ++k)
							sum += packA[k * mLen + r] * uCol[k];
						dst[r] -= sum;
					}
				}
			}
		}

		template<std::floating_point RealT, typename PivotT>
		LA_ALWAYS_INLINE void PluBlocked(RealT* const __restrict a, PivotT* const __restrict pivots, const std::size_t n, const std::size_t ld) noexcept
		{
			constexpr std::size_t nb = 32;
			for (std::size_t j = 0; j < n; j += nb)
			{
				const std::size_t jb = std::min(nb, n - j);
				const std::size_t m = n - j;
				for (std::size_t k = 0; k < jb; ++k)
				{
					const std::size_t col = j + k;
					RealT* const ak = a + col * ld;

					std::size_t p = col;
					RealT pivotMagnitude = std::abs(ak[col]);
					for (std::size_t i = col + 1; i < n; ++i)
					{
						const RealT magnitude = std::abs(ak[i]);
						if (magnitude > pivotMagnitude)
						{
							p = i;
							pivotMagnitude = magnitude;
						}
					}
					pivots[col] = static_cast<PivotT>(p + 1);
					if (la::IsEqual(pivotMagnitude, RealT { 0 }))
						continue;

					if (p != col)
					{
						for (std::size_t c = j; c < j + jb; ++c)
							std::swap(a[c * ld + col], a[c * ld + p]);
					}

					const std::size_t nBelow = m - k - 1;
					if (nBelow > 0)
					{
						Scale(ak + col + 1, RealT { 1 } / ak[col], nBelow);
						std::size_t c = col + 1;
						for (; c + 3 < j + jb; c += 4)
							PluUpdateCols<4>(a, ak, col, c, ld, nBelow);
						for (; c + 1 < j + jb; c += 2)
							PluUpdateCols<2>(a, ak, col, c, ld, nBelow);
						for (; c < j + jb; ++c)
						{
							RealT* const aj = a + c * ld;
							ScaledMultiplyAddEqual(aj + col + 1, ak + col + 1, -aj[col], nBelow);
						}
					}
				}

				for (std::size_t k = 0; k < jb; ++k)
				{
					const std::size_t row1 = j + k;
					const std::size_t row2 = static_cast<std::size_t>(pivots[row1] - 1);
					if (row2 != row1)
					{
						for (std::size_t c = 0; c < j; ++c)
							std::swap(a[c * ld + row1], a[c * ld + row2]);
						for (std::size_t c = j + jb; c < n; ++c)
							std::swap(a[c * ld + row1], a[c * ld + row2]);
					}
				}

				const std::size_t rem = n - j - jb;
				if (rem > 0)
				{
					const RealT* const l11 = a + j * ld + j;
					RealT* const u12 = a + (j + jb) * ld + j;
					for (std::size_t c = 0; c < rem; ++c)
						LowerSolve<DiagonalType::Unit>(u12 + c * ld, l11, jb, ld);

					PluGemmSubPanel(a + (j + jb) * ld + j + jb, a + j * ld + j + jb, u12, rem, jb, ld);
				}
			}
		}
#endif

		template<std::floating_point RealT, typename PivotT>
		LA_ALWAYS_INLINE constexpr void PluFactorWorker(RealT* const __restrict a, PivotT* const __restrict pivots, const std::size_t n, const std::size_t ld) noexcept
		{
#if !SIMD_HAS_AVX512F
			if (!std::is_constant_evaluated() && n > 64u)
			{
				PluBlocked(a, pivots, n, ld);
				return;
			}
#endif
			for (std::size_t k = 0; k < n; ++k)
			{
				RealT* const ak = a + k * ld;

				std::size_t p = k;
				RealT pivotMagnitude = std::abs(ak[k]);
				for (std::size_t i = k + 1; i < n; ++i)
				{
					const RealT magnitude = std::abs(ak[i]);
					if (magnitude > pivotMagnitude)
					{
						p = i;
						pivotMagnitude = magnitude;
					}
				}
				pivots[k] = static_cast<PivotT>(p + 1);
				if (la::IsEqual(pivotMagnitude, RealT { 0 }))
					continue;

				if (p != k)
				{
					for (std::size_t j = 0; j < n; ++j)
						std::swap(a[j * ld + k], a[j * ld + p]);
				}

				const std::size_t nBelow = n - k - 1;
				if (nBelow > 0)
				{
					Scale(ak + k + 1, RealT { 1 } / ak[k], nBelow);
					std::size_t j = k + 1;
					if (!std::is_constant_evaluated())
					{
						for (; j + 3 < n; j += 4)
							PluUpdateCols<4>(a, ak, k, j, ld, nBelow);
						for (; j + 1 < n; j += 2)
							PluUpdateCols<2>(a, ak, k, j, ld, nBelow);
					}
					for (; j < n; ++j)
					{
						RealT* const aj = a + j * ld;
						ScaledMultiplyAddEqual(aj + k + 1, ak + k + 1, -aj[k], nBelow);
					}
				}
			}
		}

		template<MatrixOperation OpM, std::floating_point RealT, typename PivotT>
		LA_ALWAYS_INLINE constexpr void PluSolveWorker(RealT* const __restrict x, const RealT* const __restrict a, const PivotT* const __restrict pivots, const std::size_t n,
									  const std::size_t ld) noexcept
		{
			if constexpr (OpM == MatrixOperation::NoOp)
			{
				for (std::size_t k = 0; k < n; ++k)
					std::swap(x[k], x[static_cast<std::size_t>(pivots[k] - 1)]);
				LowerSolve<DiagonalType::Unit>(x, a, n, ld);
				UpperSolve(x, a, n, ld);
			}
			else
			{
				UpperTransposeSolve(x, a, n, ld);
				LowerTransposeSolve<DiagonalType::Unit>(x, a, n, ld);
				for (std::size_t k = n; k-- > 0;)
					std::swap(x[k], x[static_cast<std::size_t>(pivots[k] - 1)]);
			}
		}

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void QrFactorUnblocked(RealT* const __restrict a, RealT* const __restrict tau, const std::size_t m, const std::size_t n, const std::size_t ld) noexcept
		{
			for (std::size_t k = 0; k < n; ++k)
			{
				RealT* const ak = a + k * ld;
				const std::size_t nBelow = m - k - 1;

				const RealT xNorm = (nBelow > 0) ? EuclideanNorm(ak + k + 1, nBelow) : RealT { 0 };
				tau[k] = RealT { 0 };
				if (la::IsEqual(xNorm, RealT { 0 }))
					continue;

				const RealT alpha = ak[k];
				const RealT beta = -std::copysign(std::hypot(alpha, xNorm), alpha);
				tau[k] = (beta - alpha) / beta;
				Scale(ak + k + 1, RealT { 1 } / (alpha - beta), nBelow);
				ak[k] = beta;

				for (std::size_t j = k + 1; j < n; ++j)
					ApplyReflector(a + j * ld, ak, tau[k], k, m);
			}
		}

#if !SIMD_HAS_AVX512F
		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void QrApplyBlockReflectorLeft(RealT* const __restrict a2, const RealT* const __restrict v, const RealT* const __restrict tMat,
															const std::size_t mRem, const std::size_t nRem, const std::size_t jb, const std::size_t ld) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			constexpr std::size_t nbMax = 32;
			constexpr std::size_t ncMax = 128;
			constexpr std::size_t mc = 128;
			RealT wBuf[ncMax * nbMax];
			RealT wtBuf[ncMax * nbMax];
			RealT packA[mc * nbMax];
			RealT packB[4 * nbMax];

			for (std::size_t cBlock = 0; cBlock < nRem; cBlock += ncMax)
			{
				const std::size_t nc = std::min(ncMax, nRem - cBlock);
				RealT* const a2Blk = a2 + cBlock * ld;

				// Step 1: W(0:nc-1, 0:jb-1) = A2_blk^T * V (V is unit lower trapezoidal)
				for (std::size_t k = 0; k < jb; ++k)
				{
					const RealT* const vk = v + k * ld;
					const std::size_t len = mRem - k - 1;
					RealT* const wCol = wBuf + k * nc;
					std::size_t c = 0;
					for (; c + 4 <= nc; c += 4)
					{
						const RealT* const aCols[4] = { a2Blk + c * ld, a2Blk + (c + 1) * ld, a2Blk + (c + 2) * ld, a2Blk + (c + 3) * ld };
						RealT d[4] = { aCols[0][k], aCols[1][k], aCols[2][k], aCols[3][k] };
						if (len > 0)
						{
							simd::Pack<RealT> acc[4];
							la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { acc[decltype(ci)::value] = simd::Pack<RealT>::Zero(); });
							std::size_t r = 0;
							for (; r + lanes <= len; r += lanes)
							{
								const auto vv = simd::LoadUnaligned<RealT>(vk + k + 1 + r);
								la::For<4>(
									[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
									{
										acc[decltype(ci)::value] = simd::Fma(simd::LoadUnaligned<RealT>(aCols[decltype(ci)::value] + k + 1 + r), vv, acc[decltype(ci)::value]);
									});
							}
							la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { d[decltype(ci)::value] += simd::HorizontalSum(acc[decltype(ci)::value]); });
							for (; r < len; ++r)
							{
								const RealT vr = vk[k + 1 + r];
								la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { d[decltype(ci)::value] += aCols[decltype(ci)::value][k + 1 + r] * vr; });
							}
						}
						la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { wCol[c + decltype(ci)::value] = d[decltype(ci)::value]; });
					}
					for (; c < nc; ++c)
					{
						const RealT* const aCol = a2Blk + c * ld;
						RealT d = aCol[k];
						if (len > 0)
							d += Dot(aCol + k + 1, vk + k + 1, len);
						wCol[c] = d;
					}
				}

				// Step 2: WT(k, c) = (W * T)(c, k) where T is jb x jb upper triangular
				for (std::size_t k = 0; k < jb; ++k)
				{
					RealT* const wtRow = wtBuf + k * nc;
					for (std::size_t c = 0; c < nc; ++c)
						wtRow[c] = RealT { 0 };
					for (std::size_t i = 0; i <= k; ++i)
					{
						const RealT tik = tMat[k * nbMax + i];
						const RealT* const wCol = wBuf + i * nc;
						std::size_t c = 0;
						const auto vTik = simd::Pack<RealT>::Broadcast(tik);
						for (; c + lanes <= nc; c += lanes)
							simd::StoreUnaligned(wtRow + c, simd::Fma(simd::LoadUnaligned<RealT>(wCol + c), vTik, simd::LoadUnaligned<RealT>(wtRow + c)));
						for (; c < nc; ++c)
							wtRow[c] += wCol[c] * tik;
					}
				}

				// Step 3: A2_blk -= V * WT (V is mRem x jb unit lower trapezoidal, WT is jb x nc)
				for (std::size_t r = 0; r < jb; ++r)
				{
					for (std::size_t c = 0; c < nc; ++c)
					{
						RealT sum = wtBuf[r * nc + c];
						for (std::size_t k = 0; k < r; ++k)
							sum += v[k * ld + r] * wtBuf[k * nc + c];
						a2Blk[c * ld + r] -= sum;
					}
				}

				const std::size_t remRows = mRem - jb;
				RealT* const a2Bot = a2Blk + jb;
				const RealT* const vBot = v + jb;
				for (std::size_t rBlock = 0; rBlock < remRows; rBlock += mc)
				{
					const std::size_t mLen = std::min(mc, remRows - rBlock);
					for (std::size_t k = 0; k < jb; ++k)
					{
						const RealT* const src = vBot + k * ld + rBlock;
						RealT* const dst = packA + k * mLen;
						std::size_t r = 0;
						for (; r + lanes <= mLen; r += lanes)
							simd::StoreUnaligned(dst + r, simd::LoadUnaligned<RealT>(src + r));
						for (; r < mLen; ++r)
							dst[r] = src[r];
					}

					std::size_t c = 0;
					for (; c + 4 <= nc; c += 4)
					{
						for (std::size_t k = 0; k < jb; ++k)
						{
							const RealT* const wtRow = wtBuf + k * nc + c;
							la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { packB[4 * k + decltype(ci)::value] = wtRow[decltype(ci)::value]; });
						}

						std::size_t r = 0;
						for (; r + 2 * lanes <= mLen; r += 2 * lanes)
						{
							simd::Pack<RealT> cAcc[2][4];
							la::For<2>(
								[&](const auto ri) LA_NOEXCEPT_ALWAYS_INLINE
								{
									la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { cAcc[decltype(ri)::value][decltype(ci)::value] = simd::Pack<RealT>::Zero(); });
								});
							for (std::size_t k = 0; k < jb; ++k)
							{
								const RealT* const aCol = packA + k * mLen + r;
								const RealT* const bRow = packB + 4 * k;
								const auto a0 = simd::LoadUnaligned<RealT>(aCol);
								const auto a1 = simd::LoadUnaligned<RealT>(aCol + lanes);
								la::For<4>(
									[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
									{
										const auto b = simd::Pack<RealT>::Broadcast(bRow[decltype(ci)::value]);
										cAcc[0][decltype(ci)::value] = simd::Fma(a0, b, cAcc[0][decltype(ci)::value]);
										cAcc[1][decltype(ci)::value] = simd::Fma(a1, b, cAcc[1][decltype(ci)::value]);
									});
							}
							la::For<4>(
								[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
								{
									RealT* const dst = a2Bot + (c + decltype(ci)::value) * ld + rBlock + r;
									simd::StoreUnaligned(dst, simd::LoadUnaligned<RealT>(dst) - cAcc[0][decltype(ci)::value]);
									simd::StoreUnaligned(dst + lanes, simd::LoadUnaligned<RealT>(dst + lanes) - cAcc[1][decltype(ci)::value]);
								});
						}
						for (; r + lanes <= mLen; r += lanes)
						{
							simd::Pack<RealT> cAcc[4];
							la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { cAcc[decltype(ci)::value] = simd::Pack<RealT>::Zero(); });
							for (std::size_t k = 0; k < jb; ++k)
							{
								const auto a0 = simd::LoadUnaligned<RealT>(packA + k * mLen + r);
								const RealT* const bRow = packB + 4 * k;
								la::For<4>(
									[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
									{
										const auto b = simd::Pack<RealT>::Broadcast(bRow[decltype(ci)::value]);
										cAcc[decltype(ci)::value] = simd::Fma(a0, b, cAcc[decltype(ci)::value]);
									});
							}
							la::For<4>(
								[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
								{
									RealT* const dst = a2Bot + (c + decltype(ci)::value) * ld + rBlock + r;
									simd::StoreUnaligned(dst, simd::LoadUnaligned<RealT>(dst) - cAcc[decltype(ci)::value]);
								});
						}
						for (; r < mLen; ++r)
						{
							for (std::size_t cc = 0; cc < 4; ++cc)
							{
								RealT sum = RealT { 0 };
								for (std::size_t k = 0; k < jb; ++k)
									sum += packA[k * mLen + r] * packB[4 * k + cc];
								a2Bot[(c + cc) * ld + rBlock + r] -= sum;
							}
						}
					}
					for (; c < nc; ++c)
					{
						RealT* const dst = a2Bot + c * ld + rBlock;
						for (std::size_t r = 0; r < mLen; ++r)
						{
							RealT sum = RealT { 0 };
							for (std::size_t k = 0; k < jb; ++k)
								sum += packA[k * mLen + r] * wtBuf[k * nc + c];
							dst[r] -= sum;
						}
					}
				}
			}
		}

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void QrFactorBlocked(RealT* const __restrict a, RealT* const __restrict tau, const std::size_t m, const std::size_t n, const std::size_t ld) noexcept
		{
			constexpr std::size_t nb = 32;
			RealT tMat[nb * nb];
			for (std::size_t j = 0; j < n; j += nb)
			{
				const std::size_t jb = std::min(nb, n - j);
				const std::size_t mRem = m - j;
				RealT* const v = a + j * ld + j;
				QrFactorUnblocked(v, tau + j, mRem, jb, ld);

				const std::size_t nRem = n - j - jb;
				if (nRem > 0)
				{
					// Build jb x jb upper-triangular block reflector T (dlarft)
					for (std::size_t k = 0; k < jb; ++k)
					{
						const RealT tauk = tau[j + k];
						RealT* const tCol = tMat + k * nb;
						if (la::IsEqual(tauk, RealT { 0 }))
						{
							for (std::size_t i = 0; i <= k; ++i)
								tCol[i] = RealT { 0 };
						}
						else
						{
							const RealT* const vk = v + k * ld;
							const std::size_t len = mRem - k - 1;
							for (std::size_t i = 0; i < k; ++i)
							{
								const RealT* const vi = v + i * ld;
								RealT dot = vi[k];
								if (len > 0)
									dot += Dot(vi + k + 1, vk + k + 1, len);
								tCol[i] = -tauk * dot;
							}
							// tCol[0:k-1] = T(0:k-1, 0:k-1) * tCol[0:k-1]
							for (std::size_t i = 0; i < k; ++i)
							{
								RealT sum = tMat[i * nb + i] * tCol[i];
								for (std::size_t c = i + 1; c < k; ++c)
									sum += tMat[c * nb + i] * tCol[c];
								tCol[i] = sum;
							}
							tCol[k] = tauk;
						}
					}
					QrApplyBlockReflectorLeft(a + (j + jb) * ld + j, v, tMat, mRem, nRem, jb, ld);
				}
			}
		}
#endif

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void QrFactorWorker(RealT* const __restrict a, RealT* const __restrict tau, const std::size_t m, const std::size_t n, const std::size_t ld) noexcept
		{
#if !SIMD_HAS_AVX512F
			if (std::min(m, n) > 64u)
			{
				QrFactorBlocked(a, tau, m, n, ld);
				return;
			}
#endif
			QrFactorUnblocked(a, tau, m, n, ld);
		}

		template<MatrixOperation OpM, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void QrSolveWorker(RealT* const __restrict x, const RealT* const __restrict a, const RealT* const __restrict tau, const std::size_t m,
									 const std::size_t n, const std::size_t ld) noexcept
		{
			if constexpr (OpM == MatrixOperation::NoOp)
			{
				for (std::size_t k = 0; k < n; ++k)
					ApplyReflector(x, a + k * ld, tau[k], k, m);
				UpperSolve(x, a, n, ld);
			}
			else
			{
				UpperTransposeSolve(x, a, n, ld);
				host::kernel::Zero(x + n, m - n);
				for (std::size_t k = n; k-- > 0;)
					ApplyReflector(x, a + k * ld, tau[k], k, m);
			}
		}

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void LqFactorWorker(RealT* const __restrict a, RealT* const __restrict tau, RealT* const __restrict work, const std::size_t m, const std::size_t n,
								   const std::size_t ld) noexcept
		{
			for (std::size_t k = 0; k < m; ++k)
			{
				RealT* const ak = a + k * ld;
				const std::size_t nRight = n - k - 1;
				const std::size_t nBelow = m - k - 1;

				for (std::size_t j = 0; j < nRight; ++j)
					work[j] = a[(k + 1 + j) * ld + k];
				const RealT xNorm = EuclideanNorm(work, nRight);
				tau[k] = RealT { 0 };
				if (la::IsEqual(xNorm, RealT { 0 }))
					continue;

				const RealT alpha = ak[k];
				const RealT beta = -std::copysign(std::hypot(alpha, xNorm), alpha);
				tau[k] = (beta - alpha) / beta;
				const RealT scale = RealT { 1 } / (alpha - beta);
				for (std::size_t j = k + 1; j < n; ++j)
					a[j * ld + k] *= scale;
				ak[k] = beta;

				Copy(work, ak + k + 1, nBelow);
				for (std::size_t j = k + 1; j < n; ++j)
					ScaledMultiplyAddEqual(work, a + j * ld + k + 1, a[j * ld + k], nBelow);
				Scale(work, tau[k], nBelow);
				ScaledMultiplyAddEqual(ak + k + 1, work, RealT { -1 }, nBelow);
				for (std::size_t j = k + 1; j < n; ++j)
				{
					RealT* const aj = a + j * ld;
					ScaledMultiplyAddEqual(aj + k + 1, work, -aj[k], nBelow);
				}
			}
		}

		template<MatrixOperation OpM, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void LqSolveWorker(RealT* const __restrict x, const RealT* const __restrict a, const RealT* const __restrict tau, const std::size_t m,
									 const std::size_t n, const std::size_t ld) noexcept
		{
			if constexpr (OpM == MatrixOperation::NoOp)
			{
				LowerSolve<DiagonalType::NonUnit>(x, a, m, ld);
				for (std::size_t i = m; i < n; ++i)
					x[i] = RealT { 0 };
				for (std::size_t k = m; k-- > 0;)
					ApplyRowReflector(x, a, tau[k], k, n, ld);
			}
			else
			{
				for (std::size_t k = 0; k < m; ++k)
					ApplyRowReflector(x, a, tau[k], k, n, ld);
				LowerTransposeSolve<DiagonalType::NonUnit>(x, a, m, ld);
			}
		}

#if SIMD_HAS_AVX512F
		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void CholeskyUpdate4Cols(RealT* const __restrict aj0, RealT* const __restrict aj1, RealT* const __restrict aj2, RealT* const __restrict aj3,
													const RealT* const __restrict ak, const RealT ak0, const RealT ak1, const RealT ak2, const RealT ak3,
													const std::size_t rem) noexcept
		{
			aj0[0] += ak0 * ak[0];
			aj0[1] += ak0 * ak[1];
			aj0[2] += ak0 * ak[2];
			aj1[0] += ak1 * ak[1];
			aj1[1] += ak1 * ak[2];
			aj2[0] += ak2 * ak[2];
			const std::size_t vecCount = rem - 3;
			if (vecCount == 0)
				return;
			const RealT* const __restrict akTail = ak + 3;
			RealT* const __restrict j0Tail = aj0 + 3;
			RealT* const __restrict j1Tail = aj1 + 2;
			RealT* const __restrict j2Tail = aj2 + 1;
			RealT* const __restrict j3Tail = aj3;
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			const auto v0 = simd::Pack<RealT>::Broadcast(ak0);
			const auto v1 = simd::Pack<RealT>::Broadcast(ak1);
			const auto v2 = simd::Pack<RealT>::Broadcast(ak2);
			const auto v3 = simd::Pack<RealT>::Broadcast(ak3);
			std::size_t i = 0;
			for (; i + lanes <= vecCount; i += lanes)
			{
				const auto vak = simd::LoadUnaligned<RealT>(akTail + i);
				simd::StoreUnaligned(j0Tail + i, simd::Fma(v0, vak, simd::LoadUnaligned<RealT>(j0Tail + i)));
				simd::StoreUnaligned(j1Tail + i, simd::Fma(v1, vak, simd::LoadUnaligned<RealT>(j1Tail + i)));
				simd::StoreUnaligned(j2Tail + i, simd::Fma(v2, vak, simd::LoadUnaligned<RealT>(j2Tail + i)));
				simd::StoreUnaligned(j3Tail + i, simd::Fma(v3, vak, simd::LoadUnaligned<RealT>(j3Tail + i)));
			}
			for (; i < vecCount; ++i)
			{
				const RealT aki = akTail[i];
				j0Tail[i] += ak0 * aki;
				j1Tail[i] += ak1 * aki;
				j2Tail[i] += ak2 * aki;
				j3Tail[i] += ak3 * aki;
			}
		}

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void CholeskyUpdate2Cols(RealT* const __restrict aj0, RealT* const __restrict aj1, const RealT* const __restrict ak, const RealT ak0, const RealT ak1,
													const std::size_t rem) noexcept
		{
			aj0[0] += ak0 * ak[0];
			const std::size_t vecCount = rem - 1;
			if (vecCount == 0)
				return;
			const RealT* const __restrict akTail = ak + 1;
			RealT* const __restrict j0Tail = aj0 + 1;
			RealT* const __restrict j1Tail = aj1 + 1;
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			const auto v0 = simd::Pack<RealT>::Broadcast(ak0);
			const auto v1 = simd::Pack<RealT>::Broadcast(ak1);
			std::size_t i = 0;
			for (; i + lanes <= vecCount; i += lanes)
			{
				const auto vak = simd::LoadUnaligned<RealT>(akTail + i);
				simd::StoreUnaligned(j0Tail + i, simd::Fma(v0, vak, simd::LoadUnaligned<RealT>(j0Tail + i)));
				simd::StoreUnaligned(j1Tail + i, simd::Fma(v1, vak, simd::LoadUnaligned<RealT>(j1Tail + i)));
			}
			for (; i < vecCount; ++i)
			{
				const RealT aki = akTail[i];
				j0Tail[i] += ak0 * aki;
				j1Tail[i] += ak1 * aki;
			}
		}
#endif

		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool CholeskyUnblockedLower(RealT* const __restrict a, const std::size_t n, const std::size_t ld) noexcept
		{
			constexpr std::size_t leftLookingMaxN = 64;
			RealT rowBuf[leftLookingMaxN];
			for (std::size_t k = 0; k < n; ++k)
			{
				RealT* const ak = a + k * ld;
				RealT sumSq = 0;
				for (std::size_t c = 0; c < k; ++c)
				{
					const RealT v = a[c * ld + k];
					rowBuf[c] = v;
					sumSq += v * v;
				}
				const RealT pivot = ak[k] - sumSq;
				if (pivot <= RealT { 0 } || !la::IsValid(pivot))
					return false;
				ak[k] = std::sqrt(pivot);
				const std::size_t nBelow = n - k - 1;
				if (nBelow > 0)
				{
					if (k > 0)
						GemvAxpyDynamic(ak + k + 1, a + k + 1, rowBuf, RealT { -1 }, RealT { 1 }, nBelow, k, ld);
					Scale(ak + k + 1, RealT { 1 } / ak[k], nBelow);
				}
			}
			return true;
		}

#if !SIMD_HAS_AVX512F
		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void CholeskySyrkLowerPanel(RealT* const __restrict a22, const RealT* const __restrict l21, const std::size_t rem, const std::size_t jb,
													   const std::size_t ld) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			constexpr std::size_t mc = 128;
			constexpr std::size_t nbMax = 32;
			RealT packA[mc * nbMax];
			RealT packB[4 * nbMax];

			for (std::size_t rBlock = 0; rBlock < rem; rBlock += mc)
			{
				const std::size_t mLen = std::min(mc, rem - rBlock);
				for (std::size_t k = 0; k < jb; ++k)
				{
					const RealT* const src = l21 + k * ld + rBlock;
					RealT* const dst = packA + k * mLen;
					std::size_t r = 0;
					for (; r + lanes <= mLen; r += lanes)
						simd::StoreUnaligned(dst + r, simd::LoadUnaligned<RealT>(src + r));
					for (; r < mLen; ++r)
						dst[r] = src[r];
				}

				const std::size_t rEnd = rBlock + mLen;
				std::size_t c = 0;
				for (; c + 4 <= rEnd; c += 4)
				{
					for (std::size_t k = 0; k < jb; ++k)
					{
						const RealT* const colK = l21 + k * ld + c;
						la::For<4>([&](const auto idx) LA_NOEXCEPT_ALWAYS_INLINE { packB[4 * k + decltype(idx)::value] = colK[decltype(idx)::value]; });
					}

					const std::size_t rStart = (c > rBlock) ? (c - rBlock) : 0;
					std::size_t r = rStart;
					if (c >= rBlock && r + 4 <= mLen)
					{
						for (std::size_t cc = 0; cc < 4; ++cc)
						{
							RealT* const colC = a22 + (c + cc) * ld + c;
							for (std::size_t rr = cc; rr < 4; ++rr)
							{
								RealT sum = RealT { 0 };
								for (std::size_t k = 0; k < jb; ++k)
									sum += packA[k * mLen + r + rr] * packB[4 * k + cc];
								colC[rr] -= sum;
							}
						}
						r += 4;
					}

					for (; r + 2 * lanes <= mLen; r += 2 * lanes)
					{
						simd::Pack<RealT> cAcc[2][4];
						la::For<2>(
							[&](const auto ri) LA_NOEXCEPT_ALWAYS_INLINE
							{
								la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { cAcc[decltype(ri)::value][decltype(ci)::value] = simd::Pack<RealT>::Zero(); });
							});
						for (std::size_t k = 0; k < jb; ++k)
						{
							const RealT* const aCol = packA + k * mLen + r;
							const RealT* const bRow = packB + 4 * k;
							const auto a0 = simd::LoadUnaligned<RealT>(aCol);
							const auto a1 = simd::LoadUnaligned<RealT>(aCol + lanes);
							la::For<4>(
								[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
								{
									const auto b = simd::Pack<RealT>::Broadcast(bRow[decltype(ci)::value]);
									cAcc[0][decltype(ci)::value] = simd::Fma(a0, b, cAcc[0][decltype(ci)::value]);
									cAcc[1][decltype(ci)::value] = simd::Fma(a1, b, cAcc[1][decltype(ci)::value]);
								});
						}
						la::For<4>(
							[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
							{
								RealT* const dst = a22 + (c + decltype(ci)::value) * ld + rBlock + r;
								simd::StoreUnaligned(dst, simd::LoadUnaligned<RealT>(dst) - cAcc[0][decltype(ci)::value]);
								simd::StoreUnaligned(dst + lanes, simd::LoadUnaligned<RealT>(dst + lanes) - cAcc[1][decltype(ci)::value]);
							});
					}
					for (; r + lanes <= mLen; r += lanes)
					{
						simd::Pack<RealT> cAcc[4];
						la::For<4>([&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE { cAcc[decltype(ci)::value] = simd::Pack<RealT>::Zero(); });
						for (std::size_t k = 0; k < jb; ++k)
						{
							const auto a0 = simd::LoadUnaligned<RealT>(packA + k * mLen + r);
							const RealT* const bRow = packB + 4 * k;
							la::For<4>(
								[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
								{
									const auto b = simd::Pack<RealT>::Broadcast(bRow[decltype(ci)::value]);
									cAcc[decltype(ci)::value] = simd::Fma(a0, b, cAcc[decltype(ci)::value]);
								});
						}
						la::For<4>(
							[&](const auto ci) LA_NOEXCEPT_ALWAYS_INLINE
							{
								RealT* const dst = a22 + (c + decltype(ci)::value) * ld + rBlock + r;
								simd::StoreUnaligned(dst, simd::LoadUnaligned<RealT>(dst) - cAcc[decltype(ci)::value]);
							});
					}
					for (; r < mLen; ++r)
					{
						for (std::size_t cc = 0; cc < 4; ++cc)
						{
							RealT sum = RealT { 0 };
							for (std::size_t k = 0; k < jb; ++k)
								sum += packA[k * mLen + r] * packB[4 * k + cc];
							a22[(c + cc) * ld + rBlock + r] -= sum;
						}
					}
				}
				for (; c < rEnd; ++c)
				{
					const std::size_t rStart = (c > rBlock) ? (c - rBlock) : 0;
					RealT* const dst = a22 + c * ld + rBlock;
					for (std::size_t r = rStart; r < mLen; ++r)
					{
						RealT sum = RealT { 0 };
						for (std::size_t k = 0; k < jb; ++k)
							sum += packA[k * mLen + r] * l21[k * ld + c];
						dst[r] -= sum;
					}
				}
			}
		}

		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool CholeskyBlockedLower(RealT* const __restrict a, const std::size_t n, const std::size_t ld) noexcept
		{
			constexpr std::size_t nb = 32;
			RealT l11Row[nb];
			for (std::size_t j = 0; j < n; j += nb)
			{
				const std::size_t jb = std::min(nb, n - j);
				if (!CholeskyUnblockedLower(a + j * ld + j, jb, ld))
					return false;

				const std::size_t rem = n - j - jb;
				if (rem > 0)
				{
					RealT* const l21 = a + j * ld + j + jb;
					const RealT* const l11 = a + j * ld + j;
					for (std::size_t k = 0; k < jb; ++k)
					{
						RealT* const l21k = l21 + k * ld;
						if (k > 0)
						{
							for (std::size_t c = 0; c < k; ++c)
								l11Row[c] = l11[c * ld + k];
							GemvAxpyDynamic(l21k, l21, l11Row, RealT { -1 }, RealT { 1 }, rem, k, ld);
						}
						Scale(l21k, RealT { 1 } / l11[k * ld + k], rem);
					}
					CholeskySyrkLowerPanel(a + (j + jb) * ld + j + jb, l21, rem, jb, ld);
				}
			}
			return true;
		}
#endif

		template<TriangularMatrixType T, std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool CholeskyFactorWorker(RealT* const __restrict a, const std::size_t n, const std::size_t ld) noexcept
		{
			if constexpr (T == TriangularMatrixType::Lower)
			{
				if (n <= 64u)
					return CholeskyUnblockedLower(a, n, ld);
#if !SIMD_HAS_AVX512F
				return CholeskyBlockedLower(a, n, ld);
#else
				for (std::size_t k = 0; k < n; ++k)
				{
					RealT* const ak = a + k * ld;
					if (ak[k] <= RealT { 0 } || !la::IsValid(ak[k]))
						return false;
					ak[k] = std::sqrt(ak[k]);

					if (n - k - 1 > 0)
					{
						Scale(ak + k + 1, RealT { 1 } / ak[k], n - k - 1);
						std::size_t j = k + 1;
						for (; j + 3 < n; j += 4)
						{
							RealT* const aj0 = a + j * ld;
							RealT* const aj1 = a + (j + 1) * ld;
							RealT* const aj2 = a + (j + 2) * ld;
							RealT* const aj3 = a + (j + 3) * ld;
							CholeskyUpdate4Cols(aj0 + j, aj1 + j + 1, aj2 + j + 2, aj3 + j + 3, ak + j, -ak[j], -ak[j + 1], -ak[j + 2], -ak[j + 3], n - j);
						}
						for (; j + 1 < n; j += 2)
						{
							RealT* const aj0 = a + j * ld;
							RealT* const aj1 = a + (j + 1) * ld;
							CholeskyUpdate2Cols(aj0 + j, aj1 + j + 1, ak + j, -ak[j], -ak[j + 1], n - j);
						}
						if (j < n)
						{
							RealT* const aj = a + j * ld;
							simd::Axpy(aj + j, ak + j, -ak[j], n - j);
						}
					}
				}
				return true;
#endif
			}
			else
			{
				for (std::size_t k = 0; k < n; ++k)
				{
					RealT* const ak = a + k * ld;
					const RealT pivot = ak[k] - ((k > 0) ? EuclideanNormSquared(ak, k) : RealT { 0 });
					if (pivot <= RealT { 0 } || !la::IsValid(pivot))
						return false;
					ak[k] = std::sqrt(pivot);

					const RealT inverse = RealT { 1 } / ak[k];
					for (std::size_t j = k + 1; j < n; ++j)
					{
						RealT* const aj = a + j * ld;
						const RealT dot = (k > 0) ? Dot(ak, aj, k) : RealT { 0 };
						aj[k] = (aj[k] - dot) * inverse;
					}
				}
				return true;
			}
		}

		template<TriangularMatrixType T, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void CholeskySolveWorker(RealT* const __restrict x, const RealT* const __restrict a, const std::size_t n, const std::size_t ld) noexcept
		{
			if constexpr (T == TriangularMatrixType::Lower)
			{
				LowerSolve<DiagonalType::NonUnit>(x, a, n, ld);
				LowerTransposeSolve<DiagonalType::NonUnit>(x, a, n, ld);
			}
			else
			{
				UpperTransposeSolve(x, a, n, ld);
				UpperSolve(x, a, n, ld);
			}
		}

		template<std::floating_point RealT>
		LA_ALWAYS_INLINE void SvdWorker(RealT* const __restrict t, RealT* const __restrict v, RealT* const __restrict sigma, const std::size_t m, const std::size_t n,
							  const std::size_t ldT, const std::size_t ldV) noexcept
		{
			for (std::size_t j = 0; j < n; ++j)
			{
				RealT* const vj = v + j * ldV;
				host::kernel::Zero(vj, n);
				vj[j] = RealT { 1 };
			}

			constexpr std::size_t maxSweeps = 30;
			for (std::size_t sweep = 0; sweep < maxSweeps; ++sweep)
			{
				bool isRotated = false;
				for (std::size_t p = 0; p + 1 < n; ++p)
				{
					for (std::size_t q = p + 1; q < n; ++q)
					{
						RealT* const tp = t + p * ldT;
						RealT* const tq = t + q * ldT;
						const RealT alpha = EuclideanNormSquared(tp, m);
						const RealT beta = EuclideanNormSquared(tq, m);
						const RealT gamma = Dot(tp, tq, m);
						if (std::abs(gamma) <= std::numeric_limits<RealT>::epsilon() * std::sqrt(alpha) * std::sqrt(beta))
							continue;

						const RealT zeta = (beta - alpha) / (RealT { 2 } * gamma);
						const RealT tangent = std::copysign(RealT { 1 }, zeta) / (std::abs(zeta) + std::hypot(RealT { 1 }, zeta));
						const RealT cosTheta = RealT { 1 } / std::sqrt(RealT { 1 } + tangent * tangent);
						const RealT sinTheta = cosTheta * tangent;
						ApplyGivensRotation(tp, tq, cosTheta, sinTheta, m);
						ApplyGivensRotation(v + p * ldV, v + q * ldV, cosTheta, sinTheta, n);
						isRotated = true;
					}
				}
				if (!isRotated)
					break;
			}

			for (std::size_t j = 0; j < n; ++j)
				sigma[j] = EuclideanNorm(t + j * ldT, m);
			for (std::size_t i = 0; i < n; ++i)
			{
				const auto largest = static_cast<std::size_t>(std::max_element(sigma + i, sigma + n) - sigma);
				if (largest != i)
				{
					std::swap(sigma[i], sigma[largest]);
					std::swap_ranges(t + i * ldT, t + i * ldT + m, t + largest * ldT);
					std::swap_ranges(v + i * ldV, v + i * ldV + n, v + largest * ldV);
				}
				if (la::IsNotEqual(sigma[i], RealT { 0 }))
					Scale(t + i * ldT, RealT { 1 } / sigma[i], m);
			}
		}

		template<MatrixLayout LayoutB, std::floating_point RealT>
		LA_ALWAYS_INLINE void ForEachColumn(RealT* const __restrict b, const std::size_t nRows, const std::size_t nCols, const std::size_t ldB, auto&& solve) noexcept
		{
			if constexpr (LayoutB == MatrixLayout::RowMajor)
			{
				std::vector<RealT> column(nRows);
				for (std::size_t j = 0; j < nCols; ++j)
				{
					for (std::size_t i = 0; i < nRows; ++i)
						column[i] = b[i * ldB + j];
					solve(column.data());
					for (std::size_t i = 0; i < nRows; ++i)
						b[i * ldB + j] = column[i];
				}
			}
			else
			{
				for (std::size_t j = 0; j < nCols; ++j)
					solve(b + j * ldB);
			}
		}

		template<std::floating_point ToT, std::floating_point FromT>
		[[nodiscard]] LA_ALWAYS_INLINE constexpr ToT ConvertTo(const FromT x) noexcept
		{
			if constexpr (std::is_same_v<ToT, FromT>)
				return x;
			else
				return static_cast<ToT>(x);
		}

		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool HasRegularDiagonal(const RealT* const __restrict a, const std::size_t n, const std::size_t ld) noexcept
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				const RealT d = a[i * ld + i];
				if (la::eqa(static_cast<double>(d), 0.0, 1e-15) || !la::IsValid(d))
					return false;
			}
			return true;
		}

		template<MatrixLayout LayoutA, std::floating_point RealT>
		LA_ALWAYS_INLINE void ThinSvd(const RealT* const __restrict a, const std::size_t m, const std::size_t n, const std::size_t ldA, RealT* const __restrict sigma,
									  auto&& use) noexcept
		{
			using WorkT = std::common_type_t<RealT, double>;
			const auto isTransposed = m < n;
			const auto nRows = isTransposed ? n : m;
			const auto nCols = isTransposed ? m : n;

			std::vector<WorkT> t(nRows * nCols);
			std::vector<WorkT> v(nCols * nCols);
			std::vector<WorkT> singularValues(nCols);

			const auto atA = [&](const std::size_t r, const std::size_t c) noexcept
			{
				if constexpr (LayoutA == MatrixLayout::RowMajor)
					return a[r * ldA + c];
				else
					return a[c * ldA + r];
			};

			for (std::size_t c = 0; c < nCols; ++c)
			{
				for (std::size_t r = 0; r < nRows; ++r)
					t[c * nRows + r] = ConvertTo<WorkT>(isTransposed ? atA(c, r) : atA(r, c));
			}

			SvdWorker(t.data(), v.data(), singularValues.data(), nRows, nCols, nRows, nCols);
			for (std::size_t i = 0; i < nCols; ++i)
				sigma[i] = ConvertTo<RealT>(singularValues[i]);

			if (isTransposed)
				use(std::as_const(v).data(), nCols, std::as_const(t).data(), nRows);
			else
				use(std::as_const(t).data(), nRows, std::as_const(v).data(), nCols);
		}
	}	 // namespace detail

	namespace plu
	{
		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(RealT* const __restrict a, int* const __restrict p, const std::size_t n, const std::size_t ldA) noexcept
		{
			detail::PluFactorWorker(a, p, n, ldA);
			return detail::HasRegularDiagonal(a, n, ldA);
		}

		template<MatrixLayout LayoutA = MatrixLayout::ColumnMajor, MatrixLayout LayoutB = MatrixLayout::ColumnMajor, MatrixOperation OpM = MatrixOperation::NoOp,
				 std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(RealT* const __restrict b, const RealT* const __restrict a, const int* const __restrict p, const std::size_t n,
												  const std::size_t nrhs, const std::size_t ldA, const std::size_t ldB) noexcept
		{
			constexpr auto isTransposed = (LayoutA == MatrixLayout::RowMajor) == (OpM == MatrixOperation::NoOp);
			constexpr auto storedOpM = isTransposed ? MatrixOperation::Transpose : MatrixOperation::NoOp;
			detail::ForEachColumn<LayoutB>(b, n, nrhs, ldB, [&](RealT* const __restrict x) LA_NOEXCEPT_ALWAYS_INLINE { detail::PluSolveWorker<storedOpM>(x, a, p, n, ldA); });
			return true;
		}
	}	 // namespace plu

	namespace chol
	{
		template<MatrixLayout LayoutA = MatrixLayout::ColumnMajor, std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(RealT* const __restrict a, const std::size_t n, const std::size_t ldA) noexcept
		{
			constexpr auto storedTriangle = (LayoutA == MatrixLayout::RowMajor) ? TriangularMatrixType::Upper : TriangularMatrixType::Lower;
			return detail::CholeskyFactorWorker<storedTriangle>(a, n, ldA);
		}

		template<MatrixLayout LayoutA = MatrixLayout::ColumnMajor, MatrixLayout LayoutB = MatrixLayout::ColumnMajor, std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(RealT* const __restrict b, const RealT* const __restrict a, const std::size_t n, const std::size_t nrhs,
												  const std::size_t ldA, const std::size_t ldB) noexcept
		{
			constexpr auto storedTriangle = (LayoutA == MatrixLayout::RowMajor) ? TriangularMatrixType::Upper : TriangularMatrixType::Lower;
			detail::ForEachColumn<LayoutB>(b, n, nrhs, ldB,
										   [&](RealT* const __restrict x) LA_NOEXCEPT_ALWAYS_INLINE { detail::CholeskySolveWorker<storedTriangle>(x, a, n, ldA); });
			return true;
		}
	}	 // namespace chol

	namespace qr
	{
		template<std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(RealT* const __restrict a, RealT* const __restrict tau, const std::size_t n, const std::size_t ldA) noexcept
		{
			detail::QrFactorWorker(a, tau, n, n, ldA);
			return true;
		}

		template<MatrixLayout LayoutA = MatrixLayout::ColumnMajor, MatrixLayout LayoutB = MatrixLayout::ColumnMajor, MatrixOperation OpM = MatrixOperation::NoOp,
				 std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(RealT* const __restrict b, const RealT* const __restrict a, const RealT* const __restrict tau, const std::size_t n,
												  const std::size_t nrhs, const std::size_t ldA, const std::size_t ldB) noexcept
		{
			for (std::size_t k = 0; k < n; ++k)
			{
				if (la::IsEqual(a[k + k * ldA], RealT { 0 }))
					return false;
			}

			constexpr auto isTransposed = (LayoutA == MatrixLayout::RowMajor) == (OpM == MatrixOperation::NoOp);
			constexpr auto storedOpM = isTransposed ? MatrixOperation::Transpose : MatrixOperation::NoOp;
			detail::ForEachColumn<LayoutB>(b, n, nrhs, ldB,
										   [&](RealT* const __restrict x) LA_NOEXCEPT_ALWAYS_INLINE { detail::QrSolveWorker<storedOpM>(x, a, tau, n, n, ldA); });
			return true;
		}

		template<MatrixLayout LayoutA = MatrixLayout::ColumnMajor, MatrixLayout LayoutB = MatrixLayout::ColumnMajor, MatrixOperation OpM = MatrixOperation::NoOp,
				 std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(RealT* const __restrict b, RealT* const __restrict a, const std::size_t rowsA, const std::size_t colsA,
												  const std::size_t nrhs, const std::size_t ldA, const std::size_t ldB) noexcept
		{
			constexpr auto isRowWise = (LayoutA == MatrixLayout::RowMajor);
			const auto m = isRowWise ? colsA : rowsA;
			const auto n = isRowWise ? rowsA : colsA;
			const auto bRows = std::max(rowsA, colsA);

			constexpr auto isTransposed = isRowWise == (OpM == MatrixOperation::NoOp);
			constexpr auto storedOpM = isTransposed ? MatrixOperation::Transpose : MatrixOperation::NoOp;

			std::vector<RealT> tau(std::min(m, n));

			if (m >= n)
			{
				detail::QrFactorWorker(a, tau.data(), m, n, ldA);
				if (!detail::HasRegularDiagonal(a, n, ldA))
					return false;
				detail::ForEachColumn<LayoutB>(b, bRows, nrhs, ldB,
											   [&](RealT* const __restrict x) LA_NOEXCEPT_ALWAYS_INLINE { detail::QrSolveWorker<storedOpM>(x, a, tau.data(), m, n, ldA); });
			}
			else
			{
				std::vector<RealT> work(n);
				detail::LqFactorWorker(a, tau.data(), work.data(), m, n, ldA);
				if (!detail::HasRegularDiagonal(a, m, ldA))
					return false;
				detail::ForEachColumn<LayoutB>(b, bRows, nrhs, ldB,
											   [&](RealT* const __restrict x) LA_NOEXCEPT_ALWAYS_INLINE { detail::LqSolveWorker<storedOpM>(x, a, tau.data(), m, n, ldA); });
			}
			return true;
		}
	}	 // namespace qr

	namespace svd
	{
		template<MatrixLayout LayoutA = MatrixLayout::ColumnMajor, MatrixLayout LayoutU = MatrixLayout::ColumnMajor, MatrixLayout LayoutVT = MatrixLayout::ColumnMajor,
				 std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool Factor(const RealT* const __restrict a, RealT* const __restrict sigma, RealT* const __restrict u, RealT* const __restrict vt,
												   const std::size_t m, const std::size_t n, const std::size_t ldA, const std::size_t ldU, const std::size_t ldVT) noexcept
		{
			const auto k = std::min(m, n);
			detail::ThinSvd<LayoutA>(a, m, n, ldA, sigma,
									 [&](const auto* const __restrict uBuf, const std::size_t ldUBuf, const auto* const __restrict vBuf,
										 const std::size_t ldVBuf) LA_NOEXCEPT_ALWAYS_INLINE
									 {
										 for (auto i = std::size_t { 0 }; i < k; ++i)
										 {
											 for (auto r = std::size_t { 0 }; r < m; ++r)
											 {
												 const auto val = detail::ConvertTo<RealT>(uBuf[i * ldUBuf + r]);
												 if constexpr (LayoutU == MatrixLayout::RowMajor)
													 u[r * ldU + i] = val;
												 else
													 u[i * ldU + r] = val;
											 }
											 for (auto c = std::size_t { 0 }; c < n; ++c)
											 {
												 const auto val = detail::ConvertTo<RealT>(vBuf[i * ldVBuf + c]);
												 if constexpr (LayoutVT == MatrixLayout::RowMajor)
													 vt[i * ldVT + c] = val;
												 else
													 vt[c * ldVT + i] = val;
											 }
										 }
									 });
			return true;
		}

		template<MatrixLayout LayoutB = MatrixLayout::ColumnMajor, MatrixLayout LayoutU = MatrixLayout::ColumnMajor, MatrixLayout LayoutVT = MatrixLayout::ColumnMajor,
				 std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE bool Solve(RealT* const __restrict b, const RealT* const __restrict sigma, const RealT* const __restrict u,
												  const RealT* const __restrict vt, const std::size_t m, const std::size_t n, const std::size_t k, const std::size_t nrhs,
												  const std::size_t ldB, const std::size_t ldU, const std::size_t ldVT) noexcept
		{
			const auto threshold = std::numeric_limits<RealT>::epsilon() * sigma[0];
			std::vector<RealT> coeffs(k);

			const auto atU = [&](const std::size_t r, const std::size_t c) noexcept
			{
				if constexpr (LayoutU == MatrixLayout::RowMajor)
					return u[r * ldU + c];
				else
					return u[c * ldU + r];
			};
			const auto atVT = [&](const std::size_t r, const std::size_t c) noexcept
			{
				if constexpr (LayoutVT == MatrixLayout::RowMajor)
					return vt[r * ldVT + c];
				else
					return vt[c * ldVT + r];
			};
			const auto atB = [&](const std::size_t r, const std::size_t c) noexcept -> RealT&
			{
				if constexpr (LayoutB == MatrixLayout::RowMajor)
					return b[r * ldB + c];
				else
					return b[c * ldB + r];
			};

			for (std::size_t col = 0; col < nrhs; ++col)
			{
				for (std::size_t i = 0; i < k; ++i)
				{
					if (sigma[i] > threshold)
					{
						auto dot = RealT { 0 };
						for (auto r = std::size_t { 0 }; r < m; ++r)
							dot += atU(r, i) * atB(r, col);
						coeffs[i] = dot / sigma[i];
					}
					else
						coeffs[i] = RealT { 0 };
				}
				for (auto r = std::size_t { 0 }; r < n; ++r)
				{
					auto sum = RealT { 0 };
					for (auto i = std::size_t { 0 }; i < k; ++i)
						sum += atVT(i, r) * coeffs[i];
					atB(r, col) = sum;
				}
			}
			return true;
		}

		template<MatrixLayout LayoutA = MatrixLayout::ColumnMajor, MatrixLayout LayoutB = MatrixLayout::ColumnMajor, std::floating_point RealT>
		[[nodiscard]] LA_ALWAYS_INLINE std::size_t Solve(RealT* const __restrict b, const RealT* const __restrict a, RealT* const __restrict sigma, const std::size_t m,
														 const std::size_t n, const std::size_t nrhs, const std::size_t ldA, const std::size_t ldB,
														 const RealT rcond = -1) noexcept
		{
			const auto k = std::min(m, n);
			const auto bRows = std::max(m, n);
			auto rank = std::size_t { 0 };
			detail::ThinSvd<LayoutA>(a, m, n, ldA, sigma,
									 [&](const auto* const __restrict uBuf, const std::size_t ldUBuf, const auto* const __restrict vBuf,
										 const std::size_t ldVBuf) LA_NOEXCEPT_ALWAYS_INLINE
									 {
										 const auto threshold = (rcond < RealT { 0 } ? std::numeric_limits<RealT>::epsilon() : rcond) * sigma[0];
										 while (rank < k && sigma[rank] > threshold)
											 ++rank;

										 using WorkT = std::remove_cvref_t<decltype(*uBuf)>;
										 std::vector<WorkT> coefficients(k);
										 std::vector<WorkT> column(bRows);
										 detail::ForEachColumn<LayoutB>(b, bRows, nrhs, ldB,
																		[&](RealT* const __restrict x) LA_NOEXCEPT_ALWAYS_INLINE
																		{
																			for (std::size_t r = 0; r < m; ++r)
																				column[r] = detail::ConvertTo<WorkT>(x[r]);
																			for (std::size_t i = 0; i < rank; ++i)
																				coefficients[i] = Dot(uBuf + i * ldUBuf, column.data(), m) / detail::ConvertTo<WorkT>(sigma[i]);

																			host::kernel::Zero(column.data(), n);
																			for (std::size_t i = 0; i < rank; ++i)
																				ScaledMultiplyAddEqual(column.data(), vBuf + i * ldVBuf, coefficients[i], n);
																			for (std::size_t j = 0; j < n; ++j)
																				x[j] = detail::ConvertTo<RealT>(column[j]);
																		});
									 });
			return rank;
		}
	}	 // namespace svd
}	 // namespace la::host::kernel
