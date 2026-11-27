#pragma once

#include <Simd.h>
#include "Utilities/Assert.h"
#include "Utilities/CompileTimeFor.h"

#include <array>
#include <concepts>
#include <cstddef>

namespace la::host::kernel
{
	template<std::floating_point RealT>
	SIMD_ALWAYS_INLINE constexpr void LoadTranspose(RealT* const __restrict transposeCache, const RealT* const __restrict X, const std::size_t j, const std::size_t nrX, const std::size_t ldX,
								 const std::size_t rowStride = simd::LaneCount<RealT>()) noexcept
	{
		constexpr std::size_t lanes = simd::LaneCount<RealT>();
		std::size_t i = 0;
		for (; i + lanes <= nrX; i += lanes)
		{
			std::array<simd::Pack<RealT>, lanes> xt {};
			la::For<lanes>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { xt[k] = simd::LoadUnaligned<RealT>(&X[i + ldX * (j + k)]); });
			simd::Transpose(xt);
			la::For<lanes>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { simd::StoreUnaligned(&transposeCache[(i + k) * rowStride], xt[k]); });
		}

		for (; i < nrX; ++i) [[unlikely]]
			la::For<lanes>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { transposeCache[i * rowStride + k] = X[i + ldX * (j + k)]; });
	}

	template<std::floating_point RealT>
	SIMD_ALWAYS_INLINE constexpr void LoadTransposeRemainder(RealT* const __restrict transposeCache, const RealT* const __restrict X, const std::size_t j, const std::size_t nrX,
										  const std::size_t ncX, const std::size_t ldX) noexcept
	{
		constexpr std::size_t lanes = simd::LaneCount<RealT>();
		for (std::size_t i = 0; i < nrX; ++i)
		{
			la::For<lanes>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE
						   { transposeCache[i * lanes + k] = (j + k < ncX) ? X[i + ldX * (j + k)] : RealT { 0 }; });
		}
	}

	template<std::floating_point RealT>
	SIMD_ALWAYS_INLINE constexpr void StoreTranspose(RealT* const __restrict X, const RealT* const __restrict transposeCache, const std::size_t j, const std::size_t nrX, const std::size_t ldX,
								  const std::size_t rowStride = simd::LaneCount<RealT>()) noexcept
	{
		constexpr std::size_t lanes = simd::LaneCount<RealT>();
		std::size_t i = 0;
		for (; i + lanes <= nrX; i += lanes)
		{
			std::array<simd::Pack<RealT>, lanes> xt {};
			la::For<lanes>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { xt[k] = simd::LoadUnaligned<RealT>(&transposeCache[(i + k) * rowStride]); });
			simd::Transpose(xt);
			la::For<lanes>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { simd::StoreUnaligned(&X[i + ldX * (j + k)], xt[k]); });
		}

		for (; i < nrX; ++i) [[unlikely]]
			la::For<lanes>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { X[i + ldX * (j + k)] = transposeCache[i * rowStride + k]; });
	}

	template<typename RealT>
	SIMD_ALWAYS_INLINE constexpr void Transpose(RealT* const __restrict out, const RealT* const __restrict in, const std::size_t nRows, const std::size_t nCols,
												const std::size_t ldOut, const std::size_t ldIn) noexcept
	{
		LA_ASSUME(nRows > 0 && nCols > 0);

		if (!std::is_constant_evaluated())
		{
			if constexpr (std::floating_point<RealT>)
			{
				constexpr std::size_t lanes = simd::LaneCount<RealT>();
				if constexpr (lanes > 1)
				{
					std::size_t j = 0;
					for (; j + lanes <= nCols; j += lanes)
					{
						std::size_t i = 0;
						for (; i + lanes <= nRows; i += lanes)
						{
							std::array<simd::Pack<RealT>, lanes> tile {};
							la::For<lanes>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { tile[k] = simd::LoadUnaligned<RealT>(in + i + (j + k) * ldIn); });
							simd::Transpose(tile);
							la::For<lanes>([&](const auto k) SIMD_NOEXCEPT_ALWAYS_INLINE { simd::StoreUnaligned(out + j + (i + k) * ldOut, tile[k]); });
						}
						for (; i < nRows; ++i)
							for (std::size_t k = 0; k < lanes; ++k)
								out[(j + k) + i * ldOut] = in[i + (j + k) * ldIn];
					}
					for (; j < nCols; ++j)
						for (std::size_t i = 0; i < nRows; ++i)
							out[j + i * ldOut] = in[i + j * ldIn];
					return;
				}
			}
		}

		// LCOV_EXCL_START
		for (std::size_t j = 0; j < nCols; ++j)
			for (std::size_t i = 0; i < nRows; ++i)
				out[j + i * ldOut] = in[i + j * ldIn];
		// LCOV_EXCL_STOP
	}
}	 // namespace la::host::kernel
