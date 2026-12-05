#pragma once

#include "Routines/Host/Kernels/Transpose.h"
#include <Simd.h>
#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include "Utilities/CompileTimeFor.h"
#include "Utilities/Sentinel.h"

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
	LA_ALWAYS_INLINE constexpr void SolveScalar(RealT* const __restrict x, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
							   const RealT* const __restrict upperOverDiag, const std::size_t nRows, const std::size_t stride = 1) noexcept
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
	LA_ALWAYS_INLINE constexpr void FusedMultiplySolveScalar(RealT* const __restrict x, const RealT* const __restrict aLower, const RealT* const __restrict aDiag,
											const RealT* const __restrict aUpper, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
											const RealT* const __restrict upperOverDiag, const std::size_t nRows, const std::size_t stride = 1) noexcept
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
	LA_ALWAYS_INLINE constexpr void FusedMultiplySolveScalar(RealT* const __restrict x, const RealT* const __restrict b, const RealT* const __restrict aLower,
											const RealT* const __restrict aDiag, const RealT* const __restrict aUpper, const RealT* const __restrict lower,
											const RealT* const __restrict invDiag, const RealT* const __restrict upperOverDiag, const std::size_t nRows,
											const std::size_t strideX = 1, const std::size_t strideB = 1) noexcept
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
			for (; ip1 > nBackwardUnrolls - 1; ip1 -= nBackwardUnrolls)
				la::For<nBackwardUnrolls>([&](const auto idx) LA_NOEXCEPT_ALWAYS_INLINE { backwardSubstitution(ip1 - 1 - static_cast<std::size_t>(idx)); });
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
				for (; i + nForwardUnrolls <= nrX; i += nForwardUnrolls)
					la::For<nForwardUnrolls>([&](const auto idx) LA_NOEXCEPT_ALWAYS_INLINE { forwardSubstitution(i + static_cast<std::size_t>(idx)); });

				for (; i < nrX; ++i)
					forwardSubstitution(i);
			}

			BackwardSubstitution<nTiles, nBackwardUnrolls>(Xi, transposeCache, invDiag, upperOverDiag, nrX, rowStride);
		}

		template<std::size_t nTiles, std::size_t nForwardUnrolls, std::size_t nBackwardUnrolls, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void SolveTransposed(RealT* const __restrict X, const RealT* const __restrict B, const RealT* const __restrict lower,
									   const RealT* const __restrict invDiag, const RealT* const __restrict upperOverDiag, const std::size_t nrX,
									   const std::size_t rowStrideX, const std::size_t rowStrideB) noexcept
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
				for (; i + nForwardUnrolls <= nrX; i += nForwardUnrolls)
					la::For<nForwardUnrolls>([&](const auto idx) LA_NOEXCEPT_ALWAYS_INLINE { forwardSubstitution(i + static_cast<std::size_t>(idx)); });

				for (; i < nrX; ++i)
					forwardSubstitution(i);
			}

			BackwardSubstitution<nTiles, nBackwardUnrolls>(Xi, X, invDiag, upperOverDiag, nrX, rowStrideX);
		}

		template<std::size_t nTiles, std::size_t nForwardUnrolls, std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void FusedForwardSubstitution(std::array<simd::Pack<RealT>, nTiles>& Xi, const auto& rowX, const auto& rowB,
												const RealT* const __restrict aLower, const RealT* const __restrict aDiag, const RealT* const __restrict aUpper,
												const RealT* const __restrict lower, const std::size_t nrX) noexcept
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

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls,
			 std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls, std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveVectorized(RealT* const __restrict X, RealT* const __restrict transposeCache, const RealT* const __restrict lower,
								   const RealT* const __restrict invDiag, const RealT* const __restrict upperOverDiag, const std::size_t nrX,
								   const std::size_t ncX, const std::size_t npcX, const std::size_t ldX) noexcept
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

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls,
			 std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls, std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveVectorized(RealT* const __restrict X, const RealT* const __restrict B, RealT* const __restrict transposeCache,
								   const RealT* const __restrict lower, const RealT* const __restrict invDiag, const RealT* const __restrict upperOverDiag,
								   const std::size_t nrX, const std::size_t ncX, const std::size_t npcX, const std::size_t ldX, const std::size_t ldB) noexcept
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

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls,
			 std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls, std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveRowWise(RealT* const __restrict X, const RealT* const __restrict lower, const RealT* const __restrict invDiag,
								const RealT* const __restrict upperOverDiag, const std::size_t nrX, const std::size_t ncX, const std::size_t npcX,
								const std::size_t ldX) noexcept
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

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls,
			 std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls, std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveRowWise(RealT* const __restrict X, const RealT* const __restrict B, const RealT* const __restrict lower,
								const RealT* const __restrict invDiag, const RealT* const __restrict upperOverDiag, const std::size_t nrX, const std::size_t ncX,
								const std::size_t npcX, const std::size_t ldX, const std::size_t ldB) noexcept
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

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls,
			 std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls, std::floating_point RealT>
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

	template<std::size_t nTiles = detail::optimalTiles, std::size_t nForwardUnrolls = detail::optimalForwardUnrolls,
			 std::size_t nBackwardUnrolls = detail::optimalBackwardUnrolls, std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void FusedMultiplySolveRowWise(RealT* const __restrict X, const RealT* const __restrict B, const RealT* const __restrict aLower,
											 const RealT* const __restrict aDiag, const RealT* const __restrict aUpper, const RealT* const __restrict lower,
											 const RealT* const __restrict invDiag, const RealT* const __restrict upperOverDiag, const std::size_t nrX,
											 const std::size_t ncX, const std::size_t npcX, const std::size_t ldX, const std::size_t ldB) noexcept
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
}	 // namespace la::host::kernel
