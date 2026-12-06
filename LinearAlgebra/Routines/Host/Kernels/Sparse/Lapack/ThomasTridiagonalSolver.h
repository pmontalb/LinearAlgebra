#pragma once

#include "Dense/Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Transpose.h"
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include "Utilities/CompileTimeFor.h"
#include "Utilities/Sentinel.h"
#include <Simd.h>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace la::host::kernel
{
	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void Factor(RealT* const __restrict lower, RealT* const __restrict diag, RealT* const __restrict upper, const std::size_t nRows) noexcept
	{
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(nRows >= 1);
		LA_ASSUME(la::IsNotEqual(diag[0], RealT { 0 }));
		RealT invPrevDiag = RealT { 1 } / diag[0];
		diag[0] = invPrevDiag;
		RealT prevUpperOverDiag = (nRows > 1) ? (upper[0] * invPrevDiag) : RealT { 0 };
		if (nRows > 1)
			upper[0] = prevUpperOverDiag;

		for (std::size_t i = 1; i < nRows; ++i)
		{
			const RealT li = lower[i];
			const RealT mult = li * invPrevDiag;
			LA_ASSUME(la::IsValid(mult));

			const RealT newDiag = diag[i] - li * prevUpperOverDiag;
			LA_ASSUME(la::IsNotEqual(newDiag, RealT { 0 }));
			LA_ASSUME(la::IsValid(newDiag));

			invPrevDiag = RealT { 1 } / newDiag;
			lower[i] = mult;
			diag[i] = invPrevDiag;
			if (i + 1 < nRows)
			{
				prevUpperOverDiag = upper[i] * invPrevDiag;
				upper[i] = prevUpperOverDiag;
			}
		}
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveScalar(RealT* const __restrict x, const RealT* const __restrict lower, const RealT* const __restrict invDiag, const RealT* const __restrict upperOverDiag,
												const std::size_t nRows, const std::size_t stride = 1) noexcept
	{
		for (std::size_t i = 1; i < nRows; ++i)
			x[i * stride] -= lower[i] * x[(i - 1) * stride];

		x[(nRows - 1) * stride] *= invDiag[nRows - 1];
		for (std::size_t ip1 = nRows - 1; ip1 > 0; --ip1)
		{
			const auto i = ip1 - 1;
			x[i * stride] = x[i * stride] * invDiag[i] - upperOverDiag[i] * x[(i + 1) * stride];
		}
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveScalar(RealT* const __restrict x, const RealT* const __restrict b, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
												const RealT* const __restrict upperOverDiag, const std::size_t nRows, const std::size_t strideX = 1, const std::size_t strideB = 1) noexcept
	{
		x[0] = b[0];
		for (std::size_t i = 1; i < nRows; ++i)
			x[i * strideX] = b[i * strideB] - lower[i] * x[(i - 1) * strideX];

		x[(nRows - 1) * strideX] *= invDiag[nRows - 1];
		for (std::size_t ip1 = nRows - 1; ip1 > 0; --ip1)
		{
			const auto i = ip1 - 1;
			x[i * strideX] = x[i * strideX] * invDiag[i] - upperOverDiag[i] * x[(i + 1) * strideX];
		}
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void FusedMultiplySolveScalar(RealT* const __restrict x, const RealT* const __restrict aLower, const RealT* const __restrict aDiag, const RealT* const __restrict aUpper,
															 const RealT* const __restrict lower, const RealT* const __restrict invDiag, const RealT* const __restrict upperOverDiag,
															 const std::size_t nRows, const std::size_t stride = 1) noexcept
	{
		auto xim1 = x[0];
		auto xi = x[stride];
		x[0] = aDiag[0] * xim1 + aUpper[0] * xi;
		for (std::size_t i = 1; i + 1 < nRows; ++i)
		{
			const auto xip1 = x[(i + 1) * stride];
			x[i * stride] = aLower[i] * xim1 + aDiag[i] * xi + aUpper[i] * xip1 - lower[i] * x[(i - 1) * stride];
			xim1 = xi;
			xi = xip1;
		}
		x[(nRows - 1) * stride] = aLower[nRows - 1] * xim1 + aDiag[nRows - 1] * xi - lower[nRows - 1] * x[(nRows - 2) * stride];

		x[(nRows - 1) * stride] *= invDiag[nRows - 1];
		for (std::size_t ip1 = nRows - 1; ip1 > 0; --ip1)
		{
			const auto i = ip1 - 1;
			x[i * stride] = x[i * stride] * invDiag[i] - upperOverDiag[i] * x[(i + 1) * stride];
		}
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void FusedMultiplySolveScalar(RealT* const __restrict x, const RealT* const __restrict b, const RealT* const __restrict aLower, const RealT* const __restrict aDiag,
															 const RealT* const __restrict aUpper, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
															 const RealT* const __restrict upperOverDiag, const std::size_t nRows, const std::size_t strideX = 1,
															 const std::size_t strideB = 1) noexcept
	{
		auto bim1 = b[0];
		auto bi = b[strideB];
		x[0] = aDiag[0] * bim1 + aUpper[0] * bi;
		for (std::size_t i = 1; i + 1 < nRows; ++i)
		{
			const auto bip1 = b[(i + 1) * strideB];
			x[i * strideX] = aLower[i] * bim1 + aDiag[i] * bi + aUpper[i] * bip1 - lower[i] * x[(i - 1) * strideX];
			bim1 = bi;
			bi = bip1;
		}
		x[(nRows - 1) * strideX] = aLower[nRows - 1] * bim1 + aDiag[nRows - 1] * bi - lower[nRows - 1] * x[(nRows - 2) * strideX];

		x[(nRows - 1) * strideX] *= invDiag[nRows - 1];
		for (std::size_t ip1 = nRows - 1; ip1 > 0; --ip1)
		{
			const auto i = ip1 - 1;
			x[i * strideX] = x[i * strideX] * invDiag[i] - upperOverDiag[i] * x[(i + 1) * strideX];
		}
	}

	namespace detail
	{
		template<std::size_t nTiles, std::size_t nBackwardUnrolls, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void BackwardSubstitution(std::array<simd::Pack<RealT>, nTiles>& Xi, RealT* const __restrict X, const RealT* const __restrict invDiag,
															 const RealT* const __restrict upperOverDiag, const std::size_t nrX, const std::size_t rowStride) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			const auto row = [&](const std::size_t t, const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { return &X[i * rowStride + t * lanes]; };

			const auto backwardSubstitution = [&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
			{
				const auto Di = simd::Pack<RealT>::Broadcast(invDiag[i]);
				const auto Ui = simd::Pack<RealT>::Broadcast(upperOverDiag[i]);
				la::For<nTiles>(
					[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
					{
						Xi[t] = simd::Fnma(Xi[t], Ui, simd::LoadUnaligned<RealT>(row(t, i)) * Di);
						simd::StoreUnaligned(row(t, i), Xi[t]);
					});
			};

			{
				const auto invDiagVec = simd::Pack<RealT>::Broadcast(invDiag[nrX - 1]);
				la::For<nTiles>(
					[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
					{
						Xi[t] = Xi[t] * invDiagVec;
						simd::StoreUnaligned(row(t, nrX - 1), Xi[t]);
					});
			}

			std::size_t ip1 = nrX - 1;
			if constexpr (nTiles <= 2)
			{
				for (; ip1 >= 4; ip1 -= 4)
				{
					const auto i0 = ip1 - 1;
					const auto i1 = ip1 - 2;
					const auto i2 = ip1 - 3;
					const auto i3 = ip1 - 4;
					const RealT u0s = upperOverDiag[i0];
					const RealT u1s = upperOverDiag[i1];
					const RealT u2s = upperOverDiag[i2];
					const RealT u3s = upperOverDiag[i3];
					const RealT u01s = u1s * u0s;
					const RealT u23s = u3s * u2s;
					const RealT u02s = u2s * u01s;
					const RealT u03s = u23s * u01s;

					const auto D0 = simd::Pack<RealT>::Broadcast(invDiag[i0]);
					const auto D1 = simd::Pack<RealT>::Broadcast(invDiag[i1]);
					const auto D2 = simd::Pack<RealT>::Broadcast(invDiag[i2]);
					const auto D3 = simd::Pack<RealT>::Broadcast(invDiag[i3]);
					const auto U0 = simd::Pack<RealT>::Broadcast(u0s);
					const auto U1 = simd::Pack<RealT>::Broadcast(u1s);
					const auto U2 = simd::Pack<RealT>::Broadcast(u2s);
					const auto U3 = simd::Pack<RealT>::Broadcast(u3s);
					const auto U01 = simd::Pack<RealT>::Broadcast(u01s);
					const auto U23 = simd::Pack<RealT>::Broadcast(u23s);
					const auto U02 = simd::Pack<RealT>::Broadcast(u02s);
					const auto U03 = simd::Pack<RealT>::Broadcast(u03s);

					la::For<nTiles>(
						[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
						{
							const auto d0 = simd::LoadUnaligned<RealT>(row(t, i0)) * D0;
							const auto d1 = simd::LoadUnaligned<RealT>(row(t, i1)) * D1;
							const auto d2 = simd::LoadUnaligned<RealT>(row(t, i2)) * D2;
							const auto d3 = simd::LoadUnaligned<RealT>(row(t, i3)) * D3;
							const auto c01 = simd::Fnma(d0, U1, d1);
							const auto c23 = simd::Fnma(d2, U3, d3);
							const auto c02 = simd::Fnma(c01, U2, d2);
							const auto c03 = simd::Fma(c01, U23, c23);

							const auto x0 = simd::Fnma(Xi[t], U0, d0);
							const auto x1 = simd::Fma(Xi[t], U01, c01);
							const auto x2 = simd::Fnma(Xi[t], U02, c02);
							Xi[t] = simd::Fma(Xi[t], U03, c03);
							simd::StoreUnaligned(row(t, i0), x0);
							simd::StoreUnaligned(row(t, i1), x1);
							simd::StoreUnaligned(row(t, i2), x2);
							simd::StoreUnaligned(row(t, i3), Xi[t]);
						});
				}
			}
			for (; ip1 >= 2; ip1 -= 2)
			{
				const auto i0 = ip1 - 1;
				const auto i1 = ip1 - 2;
				const auto D0 = simd::Pack<RealT>::Broadcast(invDiag[i0]);
				const auto D1 = simd::Pack<RealT>::Broadcast(invDiag[i1]);
				const auto U0 = simd::Pack<RealT>::Broadcast(upperOverDiag[i0]);
				const auto U1 = simd::Pack<RealT>::Broadcast(upperOverDiag[i1]);
				const auto U2 = simd::Pack<RealT>::Broadcast(upperOverDiag[i1] * upperOverDiag[i0]);
				la::For<nTiles>(
					[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
					{
						const auto d0 = simd::LoadUnaligned<RealT>(row(t, i0)) * D0;
						const auto d1 = simd::LoadUnaligned<RealT>(row(t, i1)) * D1;
						const auto rhs2 = simd::Fnma(d0, U1, d1);
						const auto x0 = simd::Fnma(Xi[t], U0, d0);
						Xi[t] = simd::Fma(Xi[t], U2, rhs2);
						simd::StoreUnaligned(row(t, i0), x0);
						simd::StoreUnaligned(row(t, i1), Xi[t]);
					});
			}
			for (; ip1 > 0; --ip1)
				backwardSubstitution(ip1 - 1);
		}

		template<std::size_t nTiles, std::size_t nForwardUnrolls, std::size_t nBackwardUnrolls, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void SolveTransposed(RealT* const __restrict transposeCache, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
														const RealT* const __restrict upperOverDiag, const std::size_t nrX, const std::size_t rowStride) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			const auto row = [&](const std::size_t t, const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { return &transposeCache[i * rowStride + t * lanes]; };

			std::array<simd::Pack<RealT>, nTiles> Xi {};

			{
				const auto forwardSubstitution = [&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
				{
					const auto Li = simd::Pack<RealT>::Broadcast(lower[i]);
					la::For<nTiles>(
						[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
						{
							Xi[t] = simd::Fnma(Xi[t], Li, simd::LoadUnaligned<RealT>(row(t, i)));
							simd::StoreUnaligned(row(t, i), Xi[t]);
						});
				};

				la::For<nTiles>([&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE { Xi[t] = simd::LoadUnaligned<RealT>(row(t, 0)); });
				std::size_t i = 1;
				if constexpr (nTiles <= 2)
				{
					for (; i + 3 < nrX; i += 4)
					{
						const RealT l0s = lower[i];
						const RealT l1s = lower[i + 1];
						const RealT l2s = lower[i + 2];
						const RealT l3s = lower[i + 3];
						const RealT l01s = l1s * l0s;
						const RealT l23s = l3s * l2s;
						const RealT l02s = l2s * l01s;
						const RealT l03s = l23s * l01s;

						const auto L0 = simd::Pack<RealT>::Broadcast(l0s);
						const auto L1 = simd::Pack<RealT>::Broadcast(l1s);
						const auto L2 = simd::Pack<RealT>::Broadcast(l2s);
						const auto L3 = simd::Pack<RealT>::Broadcast(l3s);
						const auto L01 = simd::Pack<RealT>::Broadcast(l01s);
						const auto L23 = simd::Pack<RealT>::Broadcast(l23s);
						const auto L02 = simd::Pack<RealT>::Broadcast(l02s);
						const auto L03 = simd::Pack<RealT>::Broadcast(l03s);

						la::For<nTiles>(
							[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
							{
								const auto b0 = simd::LoadUnaligned<RealT>(row(t, i));
								const auto b1 = simd::LoadUnaligned<RealT>(row(t, i + 1));
								const auto b2 = simd::LoadUnaligned<RealT>(row(t, i + 2));
								const auto b3 = simd::LoadUnaligned<RealT>(row(t, i + 3));
								const auto c01 = simd::Fnma(b0, L1, b1);
								const auto c23 = simd::Fnma(b2, L3, b3);
								const auto c02 = simd::Fnma(c01, L2, b2);
								const auto c03 = simd::Fma(c01, L23, c23);

								const auto x0 = simd::Fnma(Xi[t], L0, b0);
								const auto x1 = simd::Fma(Xi[t], L01, c01);
								const auto x2 = simd::Fnma(Xi[t], L02, c02);
								Xi[t] = simd::Fma(Xi[t], L03, c03);
								simd::StoreUnaligned(row(t, i), x0);
								simd::StoreUnaligned(row(t, i + 1), x1);
								simd::StoreUnaligned(row(t, i + 2), x2);
								simd::StoreUnaligned(row(t, i + 3), Xi[t]);
							});
					}
				}
				for (; i + 1 < nrX; i += 2)
				{
					const auto L0 = simd::Pack<RealT>::Broadcast(lower[i]);
					const auto L1 = simd::Pack<RealT>::Broadcast(lower[i + 1]);
					const auto L2 = simd::Pack<RealT>::Broadcast(lower[i + 1] * lower[i]);
					la::For<nTiles>(
						[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
						{
							const auto b0 = simd::LoadUnaligned<RealT>(row(t, i));
							const auto b1 = simd::LoadUnaligned<RealT>(row(t, i + 1));
							const auto rhs2 = simd::Fnma(b0, L1, b1);
							const auto x0 = simd::Fnma(Xi[t], L0, b0);
							Xi[t] = simd::Fma(Xi[t], L2, rhs2);
							simd::StoreUnaligned(row(t, i), x0);
							simd::StoreUnaligned(row(t, i + 1), Xi[t]);
						});
				}

				for (; i < nrX; ++i)
					forwardSubstitution(i);
			}

			BackwardSubstitution<nTiles, nBackwardUnrolls>(Xi, transposeCache, invDiag, upperOverDiag, nrX, rowStride);
		}

		template<std::size_t nTiles, std::size_t nForwardUnrolls, std::size_t nBackwardUnrolls, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void SolveTransposed(RealT* const __restrict X, const RealT* const __restrict B, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
														const RealT* const __restrict upperOverDiag, const std::size_t nrX, const std::size_t rowStrideX, const std::size_t rowStrideB) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			const auto rowX = [&](const std::size_t t, const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { return &X[i * rowStrideX + t * lanes]; };
			const auto rowB = [&](const std::size_t t, const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { return &B[i * rowStrideB + t * lanes]; };

			std::array<simd::Pack<RealT>, nTiles> Xi {};

			{
				const auto forwardSubstitution = [&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
				{
					const auto Li = simd::Pack<RealT>::Broadcast(lower[i]);
					la::For<nTiles>(
						[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
						{
							Xi[t] = simd::Fnma(Xi[t], Li, simd::LoadUnaligned<RealT>(rowB(t, i)));
							simd::StoreUnaligned(rowX(t, i), Xi[t]);
						});
				};

				la::For<nTiles>(
					[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
					{
						Xi[t] = simd::LoadUnaligned<RealT>(rowB(t, 0));
						simd::StoreUnaligned(rowX(t, 0), Xi[t]);
					});
				std::size_t i = 1;
				if constexpr (nTiles <= 2)
				{
					for (; i + 3 < nrX; i += 4)
					{
						const RealT l0s = lower[i];
						const RealT l1s = lower[i + 1];
						const RealT l2s = lower[i + 2];
						const RealT l3s = lower[i + 3];
						const RealT l01s = l1s * l0s;
						const RealT l23s = l3s * l2s;
						const RealT l02s = l2s * l01s;
						const RealT l03s = l23s * l01s;

						const auto L0 = simd::Pack<RealT>::Broadcast(l0s);
						const auto L1 = simd::Pack<RealT>::Broadcast(l1s);
						const auto L2 = simd::Pack<RealT>::Broadcast(l2s);
						const auto L3 = simd::Pack<RealT>::Broadcast(l3s);
						const auto L01 = simd::Pack<RealT>::Broadcast(l01s);
						const auto L23 = simd::Pack<RealT>::Broadcast(l23s);
						const auto L02 = simd::Pack<RealT>::Broadcast(l02s);
						const auto L03 = simd::Pack<RealT>::Broadcast(l03s);

						la::For<nTiles>(
							[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
							{
								const auto b0 = simd::LoadUnaligned<RealT>(rowB(t, i));
								const auto b1 = simd::LoadUnaligned<RealT>(rowB(t, i + 1));
								const auto b2 = simd::LoadUnaligned<RealT>(rowB(t, i + 2));
								const auto b3 = simd::LoadUnaligned<RealT>(rowB(t, i + 3));
								const auto c01 = simd::Fnma(b0, L1, b1);
								const auto c23 = simd::Fnma(b2, L3, b3);
								const auto c02 = simd::Fnma(c01, L2, b2);
								const auto c03 = simd::Fma(c01, L23, c23);

								const auto x0 = simd::Fnma(Xi[t], L0, b0);
								const auto x1 = simd::Fma(Xi[t], L01, c01);
								const auto x2 = simd::Fnma(Xi[t], L02, c02);
								Xi[t] = simd::Fma(Xi[t], L03, c03);
								simd::StoreUnaligned(rowX(t, i), x0);
								simd::StoreUnaligned(rowX(t, i + 1), x1);
								simd::StoreUnaligned(rowX(t, i + 2), x2);
								simd::StoreUnaligned(rowX(t, i + 3), Xi[t]);
							});
					}
				}
				for (; i + 1 < nrX; i += 2)
				{
					const auto L0 = simd::Pack<RealT>::Broadcast(lower[i]);
					const auto L1 = simd::Pack<RealT>::Broadcast(lower[i + 1]);
					const auto L2 = simd::Pack<RealT>::Broadcast(lower[i + 1] * lower[i]);
					la::For<nTiles>(
						[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
						{
							const auto b0 = simd::LoadUnaligned<RealT>(rowB(t, i));
							const auto b1 = simd::LoadUnaligned<RealT>(rowB(t, i + 1));
							const auto rhs2 = simd::Fnma(b0, L1, b1);
							const auto x0 = simd::Fnma(Xi[t], L0, b0);
							Xi[t] = simd::Fma(Xi[t], L2, rhs2);
							simd::StoreUnaligned(rowX(t, i), x0);
							simd::StoreUnaligned(rowX(t, i + 1), Xi[t]);
						});
				}

				for (; i < nrX; ++i)
					forwardSubstitution(i);
			}

			BackwardSubstitution<nTiles, nBackwardUnrolls>(Xi, X, invDiag, upperOverDiag, nrX, rowStrideX);
		}

		template<std::size_t nTiles, std::size_t nForwardUnrolls, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void FusedForwardSubstitution(std::array<simd::Pack<RealT>, nTiles>& Xi, const auto& rowX, const auto& rowB, const RealT* const __restrict aLower,
																 const RealT* const __restrict aDiag, const RealT* const __restrict aUpper, const RealT* const __restrict lower,
																 const std::size_t nrX) noexcept
		{
			std::array<simd::Pack<RealT>, nTiles> bim1 {};
			std::array<simd::Pack<RealT>, nTiles> Bi {};

			{
				const auto AD0 = simd::Pack<RealT>::Broadcast(aDiag[0]);
				const auto AU0 = simd::Pack<RealT>::Broadcast(aUpper[0]);
				la::For<nTiles>(
					[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
					{
						bim1[t] = simd::LoadUnaligned<RealT>(rowB(t, 0));
						Bi[t] = simd::LoadUnaligned<RealT>(rowB(t, 1));
						Xi[t] = simd::Fma(AU0, Bi[t], AD0 * bim1[t]);
						simd::StoreUnaligned(rowX(t, 0), Xi[t]);
					});
			}

			const auto forwardSubstitution = [&](const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE
			{
				const auto ALi = simd::Pack<RealT>::Broadcast(aLower[i]);
				const auto ADi = simd::Pack<RealT>::Broadcast(aDiag[i]);
				const auto AUi = simd::Pack<RealT>::Broadcast(aUpper[i]);
				const auto Li = simd::Pack<RealT>::Broadcast(lower[i]);
				la::For<nTiles>(
					[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
					{
						const auto bip1 = simd::LoadUnaligned<RealT>(rowB(t, i + 1));
						const auto prod = simd::Fma(AUi, bip1, simd::Fma(ADi, Bi[t], ALi * bim1[t]));
						Xi[t] = simd::Fnma(Xi[t], Li, prod);
						simd::StoreUnaligned(rowX(t, i), Xi[t]);
						bim1[t] = Bi[t];
						Bi[t] = bip1;
					});
			};

			std::size_t i = 1;
			for (; i + nForwardUnrolls < nrX; i += nForwardUnrolls)
				la::For<nForwardUnrolls>([&](const auto idx) LA_NOEXCEPT_ALWAYS_INLINE { forwardSubstitution(i + static_cast<std::size_t>(idx)); });
			for (; i + 1 < nrX; ++i)
				forwardSubstitution(i);

			{
				const auto ALi = simd::Pack<RealT>::Broadcast(aLower[nrX - 1]);
				const auto ADi = simd::Pack<RealT>::Broadcast(aDiag[nrX - 1]);
				const auto Li = simd::Pack<RealT>::Broadcast(lower[nrX - 1]);
				la::For<nTiles>(
					[&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE
					{
						Xi[t] = simd::Fnma(Xi[t], Li, simd::Fma(ADi, Bi[t], ALi * bim1[t]));
						simd::StoreUnaligned(rowX(t, nrX - 1), Xi[t]);
					});
			}
		}

		template<std::size_t nTiles, std::size_t nForwardUnrolls, std::size_t nBackwardUnrolls, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void FusedMultiplySolveTransposed(RealT* const __restrict X, const RealT* const __restrict aLower, const RealT* const __restrict aDiag,
																	 const RealT* const __restrict aUpper, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
																	 const RealT* const __restrict upperOverDiag, const std::size_t nrX, const std::size_t rowStride) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			const auto row = [&](const std::size_t t, const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { return &X[i * rowStride + t * lanes]; };

			std::array<simd::Pack<RealT>, nTiles> Xi {};
			FusedForwardSubstitution<nTiles, nForwardUnrolls>(Xi, row, row, aLower, aDiag, aUpper, lower, nrX);
			BackwardSubstitution<nTiles, nBackwardUnrolls>(Xi, X, invDiag, upperOverDiag, nrX, rowStride);
		}

		template<std::size_t nTiles, std::size_t nForwardUnrolls, std::size_t nBackwardUnrolls, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void FusedMultiplySolveTransposed(RealT* const __restrict X, const RealT* const __restrict B, const RealT* const __restrict aLower,
																	 const RealT* const __restrict aDiag, const RealT* const __restrict aUpper, const RealT* const __restrict lower,
																	 const RealT* const __restrict invDiag, const RealT* const __restrict upperOverDiag, const std::size_t nrX,
																	 const std::size_t rowStrideX, const std::size_t rowStrideB) noexcept
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			const auto rowX = [&](const std::size_t t, const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { return &X[i * rowStrideX + t * lanes]; };
			const auto rowB = [&](const std::size_t t, const std::size_t i) LA_NOEXCEPT_ALWAYS_INLINE { return &B[i * rowStrideB + t * lanes]; };

			std::array<simd::Pack<RealT>, nTiles> Xi {};
			FusedForwardSubstitution<nTiles, nForwardUnrolls>(Xi, rowX, rowB, aLower, aDiag, aUpper, lower, nrX);
			BackwardSubstitution<nTiles, nBackwardUnrolls>(Xi, X, invDiag, upperOverDiag, nrX, rowStrideX);
		}

#if SIMD_HAS_AVX512F
		inline constexpr std::size_t optimalTiles = 6;
#else
		inline constexpr std::size_t optimalTiles = 3;
#endif
		inline constexpr std::size_t optimalForwardUnrolls = 4;
		inline constexpr std::size_t optimalBackwardUnrolls = 2;
	}	 // namespace detail

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls, std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls,
			 std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveVectorized(RealT* const __restrict X, RealT* const __restrict transposeCache, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
													const RealT* const __restrict upperOverDiag, const std::size_t nrX, const std::size_t ncX, const std::size_t npcX, const std::size_t ldX) noexcept
	{
		constexpr std::size_t lanes = simd::LaneCount<RealT>();
		constexpr auto rowStride = nTiles * lanes;

		std::size_t j = 0;
		for (; j + nTiles * lanes <= npcX; j += nTiles * lanes)
		{
			la::For<nTiles>([&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE { LoadTranspose(transposeCache + t * lanes, X, j + t * lanes, nrX, ldX, rowStride); });
			detail::SolveTransposed<nTiles, nForwardUnrolls, nBackwardUnrolls>(transposeCache, lower, invDiag, upperOverDiag, nrX, rowStride);
			la::For<nTiles>([&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE { StoreTranspose(X, transposeCache + t * lanes, j + t * lanes, nrX, ldX, rowStride); });
		}

		for (; j + lanes <= npcX; j += lanes)
		{
			LoadTranspose(transposeCache, X, j, nrX, ldX);
			detail::SolveTransposed<1, nForwardUnrolls, nBackwardUnrolls>(transposeCache, lower, invDiag, upperOverDiag, nrX, lanes);
			StoreTranspose(X, transposeCache, j, nrX, ldX);
		}

		for (; j < ncX; ++j) [[unlikely]]
			SolveScalar(X + ldX * j, lower, invDiag, upperOverDiag, nrX);
	}

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls, std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls,
			 std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveVectorized(RealT* const __restrict X, const RealT* const __restrict B, RealT* const __restrict transposeCache, const RealT* const __restrict lower,
													const RealT* const __restrict invDiag, const RealT* const __restrict upperOverDiag, const std::size_t nrX, const std::size_t ncX,
													const std::size_t npcX, const std::size_t ldX, const std::size_t ldB) noexcept
	{
		constexpr std::size_t lanes = simd::LaneCount<RealT>();
		constexpr std::size_t rowStride = nTiles * lanes;

		std::size_t j = 0;
		for (; j + nTiles * lanes <= npcX; j += nTiles * lanes)
		{
			la::For<nTiles>([&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE { LoadTranspose(transposeCache + t * lanes, B, j + t * lanes, nrX, ldB, rowStride); });
			detail::SolveTransposed<nTiles, nForwardUnrolls, nBackwardUnrolls>(transposeCache, lower, invDiag, upperOverDiag, nrX, rowStride);
			la::For<nTiles>([&](const auto t) LA_NOEXCEPT_ALWAYS_INLINE { StoreTranspose(X, transposeCache + t * lanes, j + t * lanes, nrX, ldX, rowStride); });
		}

		for (; j + lanes <= npcX; j += lanes)
		{
			LoadTranspose(transposeCache, B, j, nrX, ldB);
			detail::SolveTransposed<1, nForwardUnrolls, nBackwardUnrolls>(transposeCache, lower, invDiag, upperOverDiag, nrX, lanes);
			StoreTranspose(X, transposeCache, j, nrX, ldX);
		}

		for (; j < ncX; ++j) [[unlikely]]
			SolveScalar(X + ldX * j, B + ldB * j, lower, invDiag, upperOverDiag, nrX);
	}

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls, std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls,
			 std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveRowWise(RealT* const __restrict X, const RealT* const __restrict lower, const RealT* const __restrict invDiag, const RealT* const __restrict upperOverDiag,
												 const std::size_t nrX, const std::size_t ncX, const std::size_t npcX, const std::size_t ldX) noexcept
	{
		constexpr std::size_t lanes = simd::LaneCount<RealT>();
		std::size_t j = 0;
		for (; j + nTiles * lanes <= npcX; j += nTiles * lanes)
			detail::SolveTransposed<nTiles, nForwardUnrolls, nBackwardUnrolls>(X + j, lower, invDiag, upperOverDiag, nrX, ldX);

		for (; j + lanes <= npcX; j += lanes)
			detail::SolveTransposed<1, nForwardUnrolls, nBackwardUnrolls>(X + j, lower, invDiag, upperOverDiag, nrX, ldX);

		for (; j < ncX; ++j) [[unlikely]]
			SolveScalar(X + j, lower, invDiag, upperOverDiag, nrX, ldX);
	}

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls, std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls,
			 std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveRowWise(RealT* const __restrict X, const RealT* const __restrict B, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
												 const RealT* const __restrict upperOverDiag, const std::size_t nrX, const std::size_t ncX, const std::size_t npcX, const std::size_t ldX,
												 const std::size_t ldB) noexcept
	{
		constexpr std::size_t lanes = simd::LaneCount<RealT>();
		std::size_t j = 0;
		for (; j + nTiles * lanes <= npcX; j += nTiles * lanes)
			detail::SolveTransposed<nTiles, nForwardUnrolls, nBackwardUnrolls>(X + j, B + j, lower, invDiag, upperOverDiag, nrX, ldX, ldB);

		for (; j + lanes <= npcX; j += lanes)
			detail::SolveTransposed<1, nForwardUnrolls, nBackwardUnrolls>(X + j, B + j, lower, invDiag, upperOverDiag, nrX, ldX, ldB);

		for (; j < ncX; ++j) [[unlikely]]
			SolveScalar(X + j, B + j, lower, invDiag, upperOverDiag, nrX, ldX, ldB);
	}

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls, std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls,
			 std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void FusedMultiplySolveRowWise(RealT* const __restrict X, const RealT* const __restrict aLower, const RealT* const __restrict aDiag,
															  const RealT* const __restrict aUpper, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
															  const RealT* const __restrict upperOverDiag, const std::size_t nrX, const std::size_t ncX, const std::size_t npcX,
															  const std::size_t ldX) noexcept
	{
		constexpr std::size_t lanes = simd::LaneCount<RealT>();
		std::size_t j = 0;
		for (; j + nTiles * lanes <= npcX; j += nTiles * lanes)
			detail::FusedMultiplySolveTransposed<nTiles, nForwardUnrolls, nBackwardUnrolls>(X + j, aLower, aDiag, aUpper, lower, invDiag, upperOverDiag, nrX, ldX);

		for (; j + lanes <= npcX; j += lanes)
			detail::FusedMultiplySolveTransposed<1, nForwardUnrolls, nBackwardUnrolls>(X + j, aLower, aDiag, aUpper, lower, invDiag, upperOverDiag, nrX, ldX);

		for (; j < ncX; ++j) [[unlikely]]
			FusedMultiplySolveScalar(X + j, aLower, aDiag, aUpper, lower, invDiag, upperOverDiag, nrX, ldX);
	}

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls, std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls,
			 std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void FusedMultiplySolveRowWise(RealT* const __restrict X, const RealT* const __restrict B, const RealT* const __restrict aLower, const RealT* const __restrict aDiag,
															  const RealT* const __restrict aUpper, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
															  const RealT* const __restrict upperOverDiag, const std::size_t nrX, const std::size_t ncX, const std::size_t npcX, const std::size_t ldX,
															  const std::size_t ldB) noexcept
	{
		constexpr std::size_t lanes = simd::LaneCount<RealT>();
		std::size_t j = 0;
		for (; j + nTiles * lanes <= npcX; j += nTiles * lanes)
			detail::FusedMultiplySolveTransposed<nTiles, nForwardUnrolls, nBackwardUnrolls>(X + j, B + j, aLower, aDiag, aUpper, lower, invDiag, upperOverDiag, nrX, ldX, ldB);

		for (; j + lanes <= npcX; j += lanes)
			detail::FusedMultiplySolveTransposed<1, nForwardUnrolls, nBackwardUnrolls>(X + j, B + j, aLower, aDiag, aUpper, lower, invDiag, upperOverDiag, nrX, ldX, ldB);

		for (; j < ncX; ++j) [[unlikely]]
			FusedMultiplySolveScalar(X + j, B + j, aLower, aDiag, aUpper, lower, invDiag, upperOverDiag, nrX, ldX, ldB);
	}

	template<typename RealT>
	LA_ALWAYS_INLINE void ThomasAlgorithm(RealT* const __restrict out, const std::size_t ldOut, const RealT* const __restrict lower, const RealT* const __restrict diag,
										  const RealT* const __restrict upper, const RealT* const __restrict rhs, const std::size_t ldRhs, RealT* const __restrict workBuffer, const std::size_t nRows,
										  const std::size_t nCols, const MatrixOperation opB) noexcept
	{
		LA_ASSUME(out != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(rhs != nullptr);
		LA_ASSUME(workBuffer != nullptr);
		LA_ASSUME(nRows >= 3);
		LA_ASSUME(nCols > 0);

		const RealT* const __restrict lowerDiag = (opB == MatrixOperation::None) ? lower : (upper - 1);
		const RealT* const __restrict upperDiag = (opB == MatrixOperation::None) ? upper : (lower + 1);

		const RealT diagInverse = RealT { 1 } / diag[0];
		workBuffer[0] = upperDiag[0] * diagInverse;
		for (std::size_t i = 1; i < nRows; ++i)
		{
			const RealT m = RealT { 1 } / (diag[i] - lowerDiag[i] * workBuffer[i - 1]);
			workBuffer[i] = upperDiag[i] * m;
		}

		for (std::size_t j = 0; j < nCols; ++j)
		{
			out[0 + j * ldOut] = rhs[0 + j * ldRhs] * diagInverse;
			for (std::size_t i = 1; i < nRows; ++i)
			{
				const RealT m = RealT { 1 } / (diag[i] - lowerDiag[i] * workBuffer[i - 1]);
				out[i + j * ldOut] = (rhs[i + j * ldRhs] - lowerDiag[i] * out[(i - 1) + j * ldOut]) * m;
			}
			for (std::size_t iIter = nRows - 1; iIter != 0; --iIter)
			{
				const std::size_t i = iIter - 1;
				out[i + j * ldOut] -= workBuffer[i] * out[iIter + j * ldOut];
			}
		}
	}
}	 // namespace la::host::kernel
