#pragma once

#include "Utilities/Assert.h"
#include "Utilities/Compare.h"
#include <Simd.h>

#include <array>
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

		std::size_t s = 1;
		for (; s + 1 <= commonSteps; s += 2)
		{
			const std::size_t i = s;
			const std::size_t j = n - 1 - s;

			const RealT rTop0 = b[i] * invDiag[i];
			const RealT rTop1 = b[i + 1] * invDiag[i + 1];
			const RealT mTop0 = mult[i];
			const RealT mTop1 = mult[i + 1];
			const RealT zTop0 = rTop0 - mTop0 * zTop;
			zTop = (rTop1 - mTop1 * rTop0) + (mTop1 * mTop0) * zTop;
			x[i] = zTop0;
			x[i + 1] = zTop;

			const RealT rBot0 = b[j] * invDiag[j];
			const RealT rBot1 = b[j - 1] * invDiag[j - 1];
			const RealT mBot0 = mult[j];
			const RealT mBot1 = mult[j - 1];
			const RealT zBot0 = rBot0 - mBot0 * zBot;
			zBot = (rBot1 - mBot1 * rBot0) + (mBot1 * mBot0) * zBot;
			x[j] = zBot0;
			x[j - 1] = zBot;
		}
		for (; s <= commonSteps; ++s)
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

		// Phase 2: Outward substitution (2-step linear recurrence halves critical-path latency)
		RealT xTop = xMid;
		RealT xBot = xMid;
		std::size_t sOut = 1;
		for (; sOut + 1 <= botLen; sOut += 2)
		{
			const std::size_t i = mid - sOut;
			const std::size_t j = mid + sOut;

			const RealT zT0 = x[i];
			const RealT zT1 = x[i - 1];
			const RealT cT0 = backCoeff[i];
			const RealT cT1 = backCoeff[i - 1];
			const RealT xTop0 = zT0 - cT0 * xTop;
			xTop = (zT1 - cT1 * zT0) + (cT1 * cT0) * xTop;
			x[i] = xTop0;
			x[i - 1] = xTop;

			const RealT zB0 = x[j];
			const RealT zB1 = x[j + 1];
			const RealT cB0 = backCoeff[j];
			const RealT cB1 = backCoeff[j + 1];
			const RealT xBot0 = zB0 - cB0 * xBot;
			xBot = (zB1 - cB1 * zB0) + (cB1 * cB0) * xBot;
			x[j] = xBot0;
			x[j + 1] = xBot;
		}
		for (; sOut <= botLen; ++sOut)
		{
			const std::size_t i = mid - sOut;
			const std::size_t j = mid + sOut;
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
		for (std::size_t sOut = 1; sOut <= botLen; ++sOut)
		{
			const std::size_t i = mid - sOut;
			const std::size_t j = mid + sOut;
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

			std::size_t s = 1;
			for (; s + 1 <= commonSteps; s += 2)
			{
				const std::size_t i = s;
				const std::size_t j = n - 1 - s;

				const RealT rTop0 = x[i] * invDiag[i];
				const RealT rTop1 = x[i + 1] * invDiag[i + 1];
				const RealT mTop0 = mult[i];
				const RealT mTop1 = mult[i + 1];
				const RealT zTop0 = rTop0 - mTop0 * zTop;
				zTop = (rTop1 - mTop1 * rTop0) + (mTop1 * mTop0) * zTop;
				x[i] = zTop0;
				x[i + 1] = zTop;

				const RealT rBot0 = x[j] * invDiag[j];
				const RealT rBot1 = x[j - 1] * invDiag[j - 1];
				const RealT mBot0 = mult[j];
				const RealT mBot1 = mult[j - 1];
				const RealT zBot0 = rBot0 - mBot0 * zBot;
				zBot = (rBot1 - mBot1 * rBot0) + (mBot1 * mBot0) * zBot;
				x[j] = zBot0;
				x[j - 1] = zBot;
			}
			for (; s <= commonSteps; ++s)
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
			std::size_t sOut = 1;
			for (; sOut + 1 <= botLen; sOut += 2)
			{
				const std::size_t i = mid - sOut;
				const std::size_t j = mid + sOut;

				const RealT zT0 = x[i];
				const RealT zT1 = x[i - 1];
				const RealT cT0 = backCoeff[i];
				const RealT cT1 = backCoeff[i - 1];
				const RealT xTop0 = zT0 - cT0 * xTop;
				xTop = (zT1 - cT1 * zT0) + (cT1 * cT0) * xTop;
				x[i] = xTop0;
				x[i - 1] = xTop;

				const RealT zB0 = x[j];
				const RealT zB1 = x[j + 1];
				const RealT cB0 = backCoeff[j];
				const RealT cB1 = backCoeff[j + 1];
				const RealT xBot0 = zB0 - cB0 * xBot;
				xBot = (zB1 - cB1 * zB0) + (cB1 * cB0) * xBot;
				x[j] = xBot0;
				x[j + 1] = xBot;
			}
			for (; sOut <= botLen; ++sOut)
			{
				const std::size_t i = mid - sOut;
				const std::size_t j = mid + sOut;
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

	// Fused explicit tridiagonal multiply (rhs = A * b) + BABE solve (T * x = rhs), avoiding intermediate rhs storage.
	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void FusedMultiplySolveBurnAtBothEnds(RealT* const __restrict x, const RealT* const __restrict b,
																	 const RealT* const __restrict aLower, const RealT* const __restrict aDiag,
																	 const RealT* const __restrict aUpper, const RealT* const __restrict mult,
																	 const RealT* const __restrict invDiag, const RealT* const __restrict backCoeff,
																	 const RealT multTopMid, const RealT multBotMid, const std::size_t n,
																	 const std::size_t strideX = 1, const std::size_t strideB = 1) noexcept
	{
		LA_ASSUME(x != nullptr);
		LA_ASSUME(b != nullptr);
		LA_ASSUME(n >= 3);

		const std::size_t mid = n / 2;
		const std::size_t topLen = mid;
		const std::size_t botLen = n - 1 - mid;
		const std::size_t commonSteps = botLen - 1;

		const RealT rhs0 = aDiag[0] * b[0] + aUpper[0] * b[strideB];
		RealT zTop = rhs0 * invDiag[0];
		x[0] = zTop;

		const RealT rhsN = aLower[n - 1] * b[(n - 2) * strideB] + aDiag[n - 1] * b[(n - 1) * strideB];
		RealT zBot = rhsN * invDiag[n - 1];
		x[(n - 1) * strideX] = zBot;

		std::size_t s = 1;
		for (; s + 1 <= commonSteps; s += 2)
		{
			const std::size_t i = s;
			const std::size_t j = n - 1 - s;

			const RealT rTop0 = (aLower[i] * b[(i - 1) * strideB] + aDiag[i] * b[i * strideB] + aUpper[i] * b[(i + 1) * strideB]) * invDiag[i];
			const RealT rTop1 = (aLower[i + 1] * b[i * strideB] + aDiag[i + 1] * b[(i + 1) * strideB] + aUpper[i + 1] * b[(i + 2) * strideB]) * invDiag[i + 1];
			const RealT mTop0 = mult[i];
			const RealT mTop1 = mult[i + 1];
			const RealT zTop0 = rTop0 - mTop0 * zTop;
			zTop = (rTop1 - mTop1 * rTop0) + (mTop1 * mTop0) * zTop;
			x[i * strideX] = zTop0;
			x[(i + 1) * strideX] = zTop;

			const RealT rBot0 = (aLower[j] * b[(j - 1) * strideB] + aDiag[j] * b[j * strideB] + aUpper[j] * b[(j + 1) * strideB]) * invDiag[j];
			const RealT rBot1 = (aLower[j - 1] * b[(j - 2) * strideB] + aDiag[j - 1] * b[(j - 1) * strideB] + aUpper[j - 1] * b[j * strideB]) * invDiag[j - 1];
			const RealT mBot0 = mult[j];
			const RealT mBot1 = mult[j - 1];
			const RealT zBot0 = rBot0 - mBot0 * zBot;
			zBot = (rBot1 - mBot1 * rBot0) + (mBot1 * mBot0) * zBot;
			x[j * strideX] = zBot0;
			x[(j - 1) * strideX] = zBot;
		}
		for (; s <= commonSteps; ++s)
		{
			const std::size_t i = s;
			const std::size_t j = n - 1 - s;
			const RealT rhsTop = aLower[i] * b[(i - 1) * strideB] + aDiag[i] * b[i * strideB] + aUpper[i] * b[(i + 1) * strideB];
			const RealT rhsBot = aLower[j] * b[(j - 1) * strideB] + aDiag[j] * b[j * strideB] + aUpper[j] * b[(j + 1) * strideB];
			zTop = rhsTop * invDiag[i] - mult[i] * zTop;
			zBot = rhsBot * invDiag[j] - mult[j] * zBot;
			x[i * strideX] = zTop;
			x[j * strideX] = zBot;
		}

		for (std::size_t i = commonSteps + 1; i < topLen; ++i)
		{
			const RealT rhsTop = aLower[i] * b[(i - 1) * strideB] + aDiag[i] * b[i * strideB] + aUpper[i] * b[(i + 1) * strideB];
			zTop = rhsTop * invDiag[i] - mult[i] * zTop;
			x[i * strideX] = zTop;
		}

		const RealT rhsMid = aLower[mid] * b[(mid - 1) * strideB] + aDiag[mid] * b[mid * strideB] + aUpper[mid] * b[(mid + 1) * strideB];
		RealT xMid = rhsMid * invDiag[mid] - multTopMid * zTop - multBotMid * zBot;
		x[mid * strideX] = xMid;

		RealT xTop = xMid;
		RealT xBot = xMid;
		for (std::size_t sOut = 1; sOut <= botLen; ++sOut)
		{
			const std::size_t i = mid - sOut;
			const std::size_t j = mid + sOut;
			xTop = x[i * strideX] - backCoeff[i] * xTop;
			xBot = x[j * strideX] - backCoeff[j] * xBot;
			x[i * strideX] = xTop;
			x[j * strideX] = xBot;
		}

		if (topLen > botLen)
			x[0] -= backCoeff[0] * xTop;
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE constexpr void FusedMultiplySolveBurnAtBothEnds(RealT* const __restrict x, const RealT* const __restrict aLower,
																	 const RealT* const __restrict aDiag, const RealT* const __restrict aUpper,
																	 const RealT* const __restrict mult, const RealT* const __restrict invDiag,
																	 const RealT* const __restrict backCoeff, const RealT multTopMid,
																	 const RealT multBotMid, const std::size_t n, const std::size_t stride = 1) noexcept
	{
		LA_ASSUME(x != nullptr);
		LA_ASSUME(n >= 3);

		const std::size_t mid = n / 2;
		const std::size_t topLen = mid;
		const std::size_t botLen = n - 1 - mid;
		const std::size_t commonSteps = botLen - 1;

		RealT bTopPrev = x[0];
		RealT bTopCurr = x[stride];
		const RealT rhs0 = aDiag[0] * bTopPrev + aUpper[0] * bTopCurr;

		RealT bBotNext = x[(n - 1) * stride];
		RealT bBotCurr = x[(n - 2) * stride];
		const RealT rhsN = aLower[n - 1] * bBotCurr + aDiag[n - 1] * bBotNext;

		RealT zTop = rhs0 * invDiag[0];
		RealT zBot = rhsN * invDiag[n - 1];
		x[0] = zTop;
		x[(n - 1) * stride] = zBot;

		for (std::size_t s = 1; s <= commonSteps; ++s)
		{
			const std::size_t i = s;
			const std::size_t j = n - 1 - s;
			const RealT bTopNext = x[(i + 1) * stride];
			const RealT bBotPrev = x[(j - 1) * stride];
			const RealT rhsTop = aLower[i] * bTopPrev + aDiag[i] * bTopCurr + aUpper[i] * bTopNext;
			const RealT rhsBot = aLower[j] * bBotPrev + aDiag[j] * bBotCurr + aUpper[j] * bBotNext;
			bTopPrev = bTopCurr;
			bTopCurr = bTopNext;
			bBotNext = bBotCurr;
			bBotCurr = bBotPrev;

			zTop = rhsTop * invDiag[i] - mult[i] * zTop;
			zBot = rhsBot * invDiag[j] - mult[j] * zBot;
			x[i * stride] = zTop;
			x[j * stride] = zBot;
		}

		for (std::size_t i = commonSteps + 1; i < topLen; ++i)
		{
			const RealT bTopNext = x[(i + 1) * stride];
			const RealT rhsTop = aLower[i] * bTopPrev + aDiag[i] * bTopCurr + aUpper[i] * bTopNext;
			bTopPrev = bTopCurr;
			bTopCurr = bTopNext;
			zTop = rhsTop * invDiag[i] - mult[i] * zTop;
			x[i * stride] = zTop;
		}

		const RealT rhsMid = aLower[mid] * bTopPrev + aDiag[mid] * bTopCurr + aUpper[mid] * bBotNext;
		RealT xMid = rhsMid * invDiag[mid] - multTopMid * zTop - multBotMid * zBot;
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

	namespace detail
	{
		template<std::floating_point RealT>
		LA_ALWAYS_INLINE constexpr void Invert6x6(const std::array<RealT, 36>& A, std::array<RealT, 36>& invA) noexcept
		{
			std::array<RealT, 72> aug {};
			for (std::size_t r = 0; r < 6; ++r)
			{
				for (std::size_t c = 0; c < 6; ++c)
					aug[r * 12 + c] = A[r * 6 + c];
				aug[r * 12 + 6 + r] = RealT { 1 };
			}
			for (std::size_t col = 0; col < 6; ++col)
			{
				std::size_t piv = col;
				RealT maxVal = std::abs(aug[col * 12 + col]);
				for (std::size_t r = col + 1; r < 6; ++r)
				{
					const RealT v = std::abs(aug[r * 12 + col]);
					if (v > maxVal)
					{
						maxVal = v;
						piv = r;
					}
				}
				if (piv != col)
				{
					for (std::size_t c = 0; c < 12; ++c)
						std::swap(aug[col * 12 + c], aug[piv * 12 + c]);
				}
				const RealT invPiv = RealT { 1 } / aug[col * 12 + col];
				for (std::size_t c = col; c < 12; ++c)
					aug[col * 12 + c] *= invPiv;
				for (std::size_t r = 0; r < 6; ++r)
				{
					if (r == col)
						continue;
					const RealT f = aug[r * 12 + col];
					if (la::IsNotEqual(f, RealT { 0 }))
					{
						for (std::size_t c = col; c < 12; ++c)
							aug[r * 12 + c] -= f * aug[col * 12 + c];
					}
				}
			}
			for (std::size_t r = 0; r < 6; ++r)
				for (std::size_t c = 0; c < 6; ++c)
					invA[r * 6 + c] = aug[r * 12 + 6 + c];
		}
	}	 // namespace detail

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE void FactorSpike4(RealT* const __restrict subMult, RealT* const __restrict subInvD, RealT* const __restrict subUOverD,
									   RealT* const __restrict subW, RealT* const __restrict subV, std::array<RealT, 36>& invS,
									   std::array<RealT, 3>& tailMult, std::array<RealT, 3>& tailInvD, std::array<RealT, 3>& tailLower,
									   const RealT* const __restrict lower, const RealT* const __restrict diag, const RealT* const __restrict upper,
									   const std::size_t n) noexcept
	{
		const std::size_t B = n / 4;
		const std::size_t n4 = 4 * B;
		const std::size_t rem = n - n4;

		RealT diagLastBlock = diag[n4 - 1];
		if (rem > 0)
		{
			RealT dCur = diag[n - 1];
			for (std::size_t r = rem; r > 0; --r)
			{
				const std::size_t idx = r - 1;
				const std::size_t k = n4 + idx;
				const RealT invD = RealT { 1 } / dCur;
				const RealT multUp = upper[k - 1] * invD;
				tailInvD[idx] = invD;
				tailMult[idx] = multUp;
				tailLower[idx] = lower[k];
				dCur = diag[k - 1] - multUp * lower[k];
			}
			diagLastBlock = dCur;
		}

		using Pack4 = simd::Pack<RealT, 4>;
		const auto oneVec = Pack4::Broadcast(RealT { 1 });

		{
			alignas(32) std::array<RealT, 4> dArr { diag[0], diag[B], diag[2 * B], diag[3 * B] };
			alignas(32) std::array<RealT, 4> uArr { upper[0], upper[B], upper[2 * B], upper[3 * B] };
			const auto d0 = Pack4::LoadAligned(dArr.data());
			const auto u0 = Pack4::LoadAligned(uArr.data());
			const auto invD0 = oneVec / d0;
			const auto uOverD0 = u0 * invD0;
			simd::StoreUnaligned(subInvD, invD0);
			simd::StoreUnaligned(subUOverD, uOverD0);
		}

		auto prevInvD = simd::LoadUnaligned<RealT, 4>(subInvD);
		auto prevUOverD = simd::LoadUnaligned<RealT, 4>(subUOverD);
		for (std::size_t i = 1; i < B; ++i)
		{
			alignas(32) std::array<RealT, 4> lArr { lower[i], lower[B + i], lower[2 * B + i], lower[3 * B + i] };
			alignas(32) std::array<RealT, 4> dArr { diag[i], diag[B + i], diag[2 * B + i], (i + 1 == B) ? diagLastBlock : diag[3 * B + i] };
			alignas(32) std::array<RealT, 4> uArr { upper[i], upper[B + i], upper[2 * B + i], upper[3 * B + i] };
			const auto lVec = Pack4::LoadAligned(lArr.data());
			const auto dVec = Pack4::LoadAligned(dArr.data());
			const auto uVec = Pack4::LoadAligned(uArr.data());
			const auto mVec = lVec * prevInvD;
			const auto dEff = simd::Fnma(lVec, prevUOverD, dVec);
			const auto invD = oneVec / dEff;
			const auto uOverD = uVec * invD;
			simd::StoreUnaligned(subMult + i * 4, mVec);
			simd::StoreUnaligned(subInvD + i * 4, invD);
			simd::StoreUnaligned(subUOverD + i * 4, uOverD);
			prevInvD = invD;
			prevUOverD = uOverD;
		}

		// Compute left spikes subW and right spikes subV in 4-wide SIMD
		alignas(32) std::array<RealT, 4> wInit { RealT { 0 }, lower[B], lower[2 * B], lower[3 * B] };
		auto wVec = Pack4::LoadAligned(wInit.data());
		simd::StoreUnaligned(subW, wVec);
		for (std::size_t i = 1; i < B; ++i)
		{
			const auto mVec = simd::LoadUnaligned<RealT, 4>(subMult + i * 4);
			wVec = -(mVec * wVec);
			simd::StoreUnaligned(subW + i * 4, wVec);
		}
		wVec = wVec * simd::LoadUnaligned<RealT, 4>(subInvD + (B - 1) * 4);
		simd::StoreUnaligned(subW + (B - 1) * 4, wVec);

		alignas(32) std::array<RealT, 4> vInit { upper[B - 1], upper[2 * B - 1], upper[3 * B - 1], RealT { 0 } };
		auto vVec = Pack4::LoadAligned(vInit.data()) * simd::LoadUnaligned<RealT, 4>(subInvD + (B - 1) * 4);
		simd::StoreUnaligned(subV + (B - 1) * 4, vVec);

		for (std::size_t ip1 = B - 1; ip1 > 0; --ip1)
		{
			const std::size_t i = ip1 - 1;
			const auto invD = simd::LoadUnaligned<RealT, 4>(subInvD + i * 4);
			const auto uOverD = simd::LoadUnaligned<RealT, 4>(subUOverD + i * 4);
			wVec = simd::Fnma(uOverD, wVec, simd::LoadUnaligned<RealT, 4>(subW + i * 4) * invD);
			vVec = -(uOverD * vVec);
			simd::StoreUnaligned(subW + i * 4, wVec);
			simd::StoreUnaligned(subV + i * 4, vVec);
		}

		// Assemble 6x6 interface matrix S and invert it
		std::array<RealT, 36> S {};
		for (std::size_t r = 0; r < 6; ++r)
			S[r * 6 + r] = RealT { 1 };
		const RealT* const wTop = subW;
		const RealT* const wBot = subW + (B - 1) * 4;
		const RealT* const vTop = subV;
		const RealT* const vBot = subV + (B - 1) * 4;
		S[0 * 6 + 1] = vBot[0];
		S[1 * 6 + 0] = wTop[1];
		S[1 * 6 + 3] = vTop[1];
		S[2 * 6 + 0] = wBot[1];
		S[2 * 6 + 3] = vBot[1];
		S[3 * 6 + 2] = wTop[2];
		S[3 * 6 + 5] = vTop[2];
		S[4 * 6 + 2] = wBot[2];
		S[4 * 6 + 5] = vBot[2];
		S[5 * 6 + 4] = wTop[3];
		detail::Invert6x6(S, invS);
	}

	template<std::floating_point RealT>
	LA_ALWAYS_INLINE void SolveSpike4(RealT* const x, const RealT* const b, RealT* const __restrict scratch,
									  const RealT* const __restrict subMult, const RealT* const __restrict subInvD,
									  const RealT* const __restrict subUOverD, const RealT* const __restrict subW,
									  const RealT* const __restrict subV, const std::array<RealT, 36>& invS,
									  const std::array<RealT, 3>& tailMult, const std::array<RealT, 3>& tailInvD,
									  const std::array<RealT, 3>& tailLower, const std::size_t n) noexcept
	{
		const std::size_t B = n / 4;
		const std::size_t n4 = 4 * B;
		const std::size_t rem = n - n4;

		std::array<RealT, 3> rhsTail {};
		RealT rhsLastBlock = b[n4 - 1];
		if (rem > 0)
		{
			rhsTail[rem - 1] = b[n - 1];
			for (std::size_t r = rem - 1; r > 0; --r)
				rhsTail[r - 1] = b[n4 + r - 1] - tailMult[r] * rhsTail[r];
			rhsLastBlock -= tailMult[0] * rhsTail[0];
		}

		using Pack4 = simd::Pack<RealT, 4>;
		const RealT* const b0 = b;
		const RealT* const b1 = b + B;
		const RealT* const b2 = b + 2 * B;
		const RealT* const b3 = b + 3 * B;

		alignas(32) std::array<RealT, 4> initArr { b0[0], b1[0], b2[0], b3[0] };
		auto zVec = Pack4::LoadAligned(initArr.data());
		simd::StoreUnaligned(scratch, zVec);

		for (std::size_t i = 1; i < B; ++i)
		{
			alignas(32) std::array<RealT, 4> bArr { b0[i], b1[i], b2[i], (i + 1 == B) ? rhsLastBlock : b3[i] };
			const auto bVec = Pack4::LoadAligned(bArr.data());
			const auto mVec = simd::LoadUnaligned<RealT, 4>(subMult + i * 4);
			zVec = simd::Fnma(mVec, zVec, bVec);
			simd::StoreUnaligned(scratch + i * 4, zVec);
		}

		auto xVec = zVec * simd::LoadUnaligned<RealT, 4>(subInvD + (B - 1) * 4);
		simd::StoreUnaligned(scratch + (B - 1) * 4, xVec);

		for (std::size_t ip1 = B - 1; ip1 > 0; --ip1)
		{
			const std::size_t i = ip1 - 1;
			const auto invD = simd::LoadUnaligned<RealT, 4>(subInvD + i * 4);
			const auto uOverD = simd::LoadUnaligned<RealT, 4>(subUOverD + i * 4);
			xVec = simd::Fnma(uOverD, xVec, simd::LoadUnaligned<RealT, 4>(scratch + i * 4) * invD);
			simd::StoreUnaligned(scratch + i * 4, xVec);
		}

		const RealT* const xTopPtr = scratch;
		const RealT* const xBotPtr = scratch + (B - 1) * 4;
		const std::array<RealT, 6> rhs6 { xBotPtr[0], xTopPtr[1], xBotPtr[1], xTopPtr[2], xBotPtr[2], xTopPtr[3] };
		std::array<RealT, 6> u6 {};
		for (std::size_t r = 0; r < 6; ++r)
		{
			RealT sum = RealT { 0 };
			for (std::size_t c = 0; c < 6; ++c)
				sum += invS[r * 6 + c] * rhs6[c];
			u6[r] = sum;
		}

		alignas(32) std::array<RealT, 4> alphaArr { RealT { 0 }, u6[0], u6[2], u6[4] };
		alignas(32) std::array<RealT, 4> betaArr { u6[1], u6[3], u6[5], RealT { 0 } };
		const auto alphaVec = Pack4::LoadAligned(alphaArr.data());
		const auto betaVec = Pack4::LoadAligned(betaArr.data());

		RealT* const x0 = x;
		RealT* const x1 = x + B;
		RealT* const x2 = x + 2 * B;
		RealT* const x3 = x + 3 * B;

		for (std::size_t i = 0; i < B; ++i)
		{
			const auto tVec = simd::LoadUnaligned<RealT, 4>(scratch + i * 4);
			const auto wVec = simd::LoadUnaligned<RealT, 4>(subW + i * 4);
			const auto vVec = simd::LoadUnaligned<RealT, 4>(subV + i * 4);
			const auto res = simd::Fnma(vVec, betaVec, simd::Fnma(wVec, alphaVec, tVec));
			alignas(32) std::array<RealT, 4> outArr {};
			simd::StoreAligned(outArr.data(), res);
			x0[i] = outArr[0];
			x1[i] = outArr[1];
			x2[i] = outArr[2];
			x3[i] = outArr[3];
		}

		if (rem > 0)
		{
			RealT xPrev = x[n4 - 1];
			for (std::size_t r = 0; r < rem; ++r)
			{
				xPrev = (rhsTail[r] - tailLower[r] * xPrev) * tailInvD[r];
				x[n4 + r] = xPrev;
			}
		}
	}
}	 // namespace la::host::kernel
