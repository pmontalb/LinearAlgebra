#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Compare.h"

#include <cmath>
#include <concepts>
#include <cstddef>

namespace la::host::kernel
{
	// Burn-At-Both-Ends (twisted) tridiagonal factorization with pre-scaled multipliers:
	//   - Top sweep    (i = 0 -> mid - 1): mult[i] = l[i] * invD[i], backCoeff[i] = u[i] * invD[i]
	//   - Bottom sweep (j = n - 1 -> mid + 1): mult[j] = u[j] * invD[j], backCoeff[j] = l[j] * invD[j]
	//   - Meeting row  (mid): invD[mid] = 1 / (d[mid] - l[mid] * backCoeff[mid - 1] - u[mid] * backCoeff[mid + 1]),
	//                         multTopMid = l[mid] * invD[mid], multBotMid = u[mid] * invD[mid]
	// This shifts the invDiag multiply into Phase 1 (off the recurrence critical path) so Phase 2 is a single
	// FMA (x_i = z_i - backCoeff_i * x_{i+-1}) with 33% less memory bandwidth.
	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void FactorBurnAtBothEnds(RealT* const __restrict mult, RealT* const __restrict invDiag, RealT* const __restrict backCoeff, RealT& multTopMid,
														 RealT& multBotMid, const RealT* const __restrict lower, const RealT* const __restrict diag,
														 const RealT* const __restrict upper, const std::size_t n) noexcept
	{
		LA_ASSUME(mult != nullptr);
		LA_ASSUME(invDiag != nullptr);
		LA_ASSUME(backCoeff != nullptr);
		LA_ASSUME(lower != nullptr);
		LA_ASSUME(diag != nullptr);
		LA_ASSUME(upper != nullptr);
		LA_ASSUME(n >= 1);

		multTopMid = RealT { 0 };
		multBotMid = RealT { 0 };

		if (n == 1)
		{
			LA_ASSUME(la::IsNotEqual(diag[0], RealT { 0 }));
			invDiag[0] = RealT { 1 } / diag[0];
			return;
		}

		const std::size_t mid = n / 2;
		const std::size_t topLen = mid;
		const std::size_t botLen = n - 1 - mid;

		LA_ASSUME(la::IsNotEqual(diag[0], RealT { 0 }));
		RealT invPrevTop = RealT { 1 } / diag[0];
		invDiag[0] = invPrevTop;
		RealT prevBackTop = upper[0] * invPrevTop;
		backCoeff[0] = prevBackTop;

		RealT prevBackBot = RealT { 0 };
		if (botLen > 0)
		{
			LA_ASSUME(la::IsNotEqual(diag[n - 1], RealT { 0 }));
			const RealT invPrevBot = RealT { 1 } / diag[n - 1];
			invDiag[n - 1] = invPrevBot;
			prevBackBot = lower[n - 1] * invPrevBot;
			backCoeff[n - 1] = prevBackBot;
		}

		const std::size_t commonSteps = (botLen > 1) ? (botLen - 1) : 0;
		for (std::size_t s = 1; s <= commonSteps; ++s)
		{
			const std::size_t i = s;
			const std::size_t j = n - 1 - s;

			const RealT li = lower[i];
			const RealT uj = upper[j];

			const RealT dTop = diag[i] - li * prevBackTop;
			const RealT dBot = diag[j] - uj * prevBackBot;
			LA_ASSUME(la::IsNotEqual(dTop, RealT { 0 }));
			LA_ASSUME(la::IsNotEqual(dBot, RealT { 0 }));

			const RealT invTop = RealT { 1 } / dTop;
			const RealT invBot = RealT { 1 } / dBot;
			invDiag[i] = invTop;
			invDiag[j] = invBot;
			mult[i] = li * invTop;
			mult[j] = uj * invBot;

			prevBackTop = upper[i] * invTop;
			prevBackBot = lower[j] * invBot;
			backCoeff[i] = prevBackTop;
			backCoeff[j] = prevBackBot;
		}

		for (std::size_t i = commonSteps + 1; i < topLen; ++i)
		{
			const RealT li = lower[i];
			const RealT dTop = diag[i] - li * prevBackTop;
			LA_ASSUME(la::IsNotEqual(dTop, RealT { 0 }));

			const RealT invTop = RealT { 1 } / dTop;
			invDiag[i] = invTop;
			mult[i] = li * invTop;
			prevBackTop = upper[i] * invTop;
			backCoeff[i] = prevBackTop;
		}

		RealT dMid = diag[mid];
		if (topLen > 0)
			dMid -= lower[mid] * prevBackTop;
		if (botLen > 0)
			dMid -= upper[mid] * prevBackBot;
		LA_ASSUME(la::IsNotEqual(dMid, RealT { 0 }));

		const RealT invMid = RealT { 1 } / dMid;
		invDiag[mid] = invMid;
		if (topLen > 0)
			multTopMid = lower[mid] * invMid;
		if (botLen > 0)
			multBotMid = upper[mid] * invMid;
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveBurnAtBothEndsContiguous(RealT* const __restrict x, const RealT* const __restrict b, const RealT* const __restrict mult,
																  const RealT* const __restrict invDiag, const RealT* const __restrict backCoeff, const RealT multTopMid,
																  const RealT multBotMid, const std::size_t n) noexcept
	{
		LA_ASSUME(x != nullptr);
		LA_ASSUME(b != nullptr);
		LA_ASSUME(mult != nullptr);
		LA_ASSUME(invDiag != nullptr);
		LA_ASSUME(backCoeff != nullptr);
		LA_ASSUME(n >= 1);

		if (n == 1)
		{
			x[0] = b[0] * invDiag[0];
			return;
		}

		const std::size_t mid = n / 2;
		const std::size_t topLen = mid;
		const std::size_t botLen = n - 1 - mid;
		const std::size_t commonSteps = (botLen > 1) ? (botLen - 1) : 0;

		// Phase 1: Inward elimination (z_i = b_i * invD_i - mult_i * z_{i-+1}); b_i * invD_i is off the critical path
		RealT zTop = b[0] * invDiag[0];
		x[0] = zTop;

		RealT zBot = RealT { 0 };
		if (botLen > 0)
		{
			zBot = b[n - 1] * invDiag[n - 1];
			x[n - 1] = zBot;
		}

		for (std::size_t s = 1; s <= commonSteps; ++s)
		{
			const std::size_t i = s;
			const std::size_t j = n - 1 - s;
			zTop = b[i] * invDiag[i] - mult[i] * zTop;
			zBot = b[j] * invDiag[j] - mult[j] * zBot;
			x[i] = zTop;
			x[j] = zBot;
		}

		for (std::size_t i = commonSteps + 1; i < topLen; ++i)
		{
			zTop = b[i] * invDiag[i] - mult[i] * zTop;
			x[i] = zTop;
		}

		RealT xMid = b[mid] * invDiag[mid];
		if (topLen > 0)
			xMid -= multTopMid * zTop;
		if (botLen > 0)
			xMid -= multBotMid * zBot;
		x[mid] = xMid;

		// Phase 2: Outward substitution (single FMA per side, 2 loads only — no invDiag!)
		RealT xTop = xMid;
		RealT xBot = xMid;
		for (std::size_t s = 1; s <= botLen; ++s)
		{
			const std::size_t i = mid - s;
			const std::size_t j = mid + s;
			xTop = x[i] - backCoeff[i] * xTop;
			xBot = x[j] - backCoeff[j] * xBot;
			x[i] = xTop;
			x[j] = xBot;
		}

		if (topLen > botLen)
			x[0] -= backCoeff[0] * xTop;
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveBurnAtBothEnds(RealT* const __restrict x, const RealT* const __restrict b, const RealT* const __restrict mult,
														const RealT* const __restrict invDiag, const RealT* const __restrict backCoeff, const RealT multTopMid,
														const RealT multBotMid, const std::size_t n, const std::size_t strideX = 1, const std::size_t strideB = 1) noexcept
	{
		if (strideX == 1 && strideB == 1)
		{
			SolveBurnAtBothEndsContiguous(x, b, mult, invDiag, backCoeff, multTopMid, multBotMid, n);
			return;
		}

		LA_ASSUME(x != nullptr);
		LA_ASSUME(b != nullptr);
		LA_ASSUME(mult != nullptr);
		LA_ASSUME(invDiag != nullptr);
		LA_ASSUME(backCoeff != nullptr);
		LA_ASSUME(n >= 1);

		if (n == 1)
		{
			x[0] = b[0] * invDiag[0];
			return;
		}

		const std::size_t mid = n / 2;
		const std::size_t topLen = mid;
		const std::size_t botLen = n - 1 - mid;
		const std::size_t commonSteps = (botLen > 1) ? (botLen - 1) : 0;

		RealT zTop = b[0] * invDiag[0];
		x[0] = zTop;

		RealT zBot = RealT { 0 };
		if (botLen > 0)
		{
			zBot = b[(n - 1) * strideB] * invDiag[n - 1];
			x[(n - 1) * strideX] = zBot;
		}

		for (std::size_t s = 1; s <= commonSteps; ++s)
		{
			const std::size_t i = s;
			const std::size_t j = n - 1 - s;
			zTop = b[i * strideB] * invDiag[i] - mult[i] * zTop;
			zBot = b[j * strideB] * invDiag[j] - mult[j] * zBot;
			x[i * strideX] = zTop;
			x[j * strideX] = zBot;
		}

		for (std::size_t i = commonSteps + 1; i < topLen; ++i)
		{
			zTop = b[i * strideB] * invDiag[i] - mult[i] * zTop;
			x[i * strideX] = zTop;
		}

		RealT xMid = b[mid * strideB] * invDiag[mid];
		if (topLen > 0)
			xMid -= multTopMid * zTop;
		if (botLen > 0)
			xMid -= multBotMid * zBot;
		x[mid * strideX] = xMid;

		RealT xTop = xMid;
		RealT xBot = xMid;
		for (std::size_t s = 1; s <= botLen; ++s)
		{
			const std::size_t i = mid - s;
			const std::size_t j = mid + s;
			xTop = x[i * strideX] - backCoeff[i] * xTop;
			xBot = x[j * strideX] - backCoeff[j] * xBot;
			x[i * strideX] = xTop;
			x[j * strideX] = xBot;
		}

		if (topLen > botLen)
			x[0] -= backCoeff[0] * xTop;
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void SolveBurnAtBothEnds(RealT* const __restrict x, const RealT* const __restrict mult, const RealT* const __restrict invDiag,
														const RealT* const __restrict backCoeff, const RealT multTopMid, const RealT multBotMid, const std::size_t n,
														const std::size_t stride = 1) noexcept
	{
		LA_ASSUME(x != nullptr);
		LA_ASSUME(mult != nullptr);
		LA_ASSUME(invDiag != nullptr);
		LA_ASSUME(backCoeff != nullptr);
		LA_ASSUME(n >= 1);

		if (n == 1)
		{
			x[0] *= invDiag[0];
			return;
		}

		const std::size_t mid = n / 2;
		const std::size_t topLen = mid;
		const std::size_t botLen = n - 1 - mid;
		const std::size_t commonSteps = (botLen > 1) ? (botLen - 1) : 0;

		if (stride == 1)
		{
			RealT zTop = x[0] * invDiag[0];
			x[0] = zTop;

			RealT zBot = RealT { 0 };
			if (botLen > 0)
			{
				zBot = x[n - 1] * invDiag[n - 1];
				x[n - 1] = zBot;
			}

			for (std::size_t s = 1; s <= commonSteps; ++s)
			{
				const std::size_t i = s;
				const std::size_t j = n - 1 - s;
				zTop = x[i] * invDiag[i] - mult[i] * zTop;
				zBot = x[j] * invDiag[j] - mult[j] * zBot;
				x[i] = zTop;
				x[j] = zBot;
			}

			for (std::size_t i = commonSteps + 1; i < topLen; ++i)
			{
				zTop = x[i] * invDiag[i] - mult[i] * zTop;
				x[i] = zTop;
			}

			RealT xMid = x[mid] * invDiag[mid];
			if (topLen > 0)
				xMid -= multTopMid * zTop;
			if (botLen > 0)
				xMid -= multBotMid * zBot;
			x[mid] = xMid;

			RealT xTop = xMid;
			RealT xBot = xMid;
			for (std::size_t s = 1; s <= botLen; ++s)
			{
				const std::size_t i = mid - s;
				const std::size_t j = mid + s;
				xTop = x[i] - backCoeff[i] * xTop;
				xBot = x[j] - backCoeff[j] * xBot;
				x[i] = xTop;
				x[j] = xBot;
			}

			if (topLen > botLen)
				x[0] -= backCoeff[0] * xTop;
			return;
		}

		RealT zTop = x[0] * invDiag[0];
		x[0] = zTop;

		RealT zBot = RealT { 0 };
		if (botLen > 0)
		{
			zBot = x[(n - 1) * stride] * invDiag[n - 1];
			x[(n - 1) * stride] = zBot;
		}

		for (std::size_t s = 1; s <= commonSteps; ++s)
		{
			const std::size_t i = s;
			const std::size_t j = n - 1 - s;
			zTop = x[i * stride] * invDiag[i] - mult[i] * zTop;
			zBot = x[j * stride] * invDiag[j] - mult[j] * zBot;
			x[i * stride] = zTop;
			x[j * stride] = zBot;
		}

		for (std::size_t i = commonSteps + 1; i < topLen; ++i)
		{
			zTop = x[i * stride] * invDiag[i] - mult[i] * zTop;
			x[i * stride] = zTop;
		}

		RealT xMid = x[mid * stride] * invDiag[mid];
		if (topLen > 0)
			xMid -= multTopMid * zTop;
		if (botLen > 0)
			xMid -= multBotMid * zBot;
		x[mid * stride] = xMid;

		RealT xTop = xMid;
		RealT xBot = xMid;
		for (std::size_t s = 1; s <= botLen; ++s)
		{
			const std::size_t i = mid - s;
			const std::size_t j = mid + s;
			xTop = x[i * stride] - backCoeff[i] * xTop;
			xBot = x[j * stride] - backCoeff[j] * xBot;
			x[i * stride] = xTop;
			x[j * stride] = xBot;
		}

		if (topLen > botLen)
			x[0] -= backCoeff[0] * xTop;
	}
}	 // namespace la::host::kernel
