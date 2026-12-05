#pragma once

#include "Utilities/Concepts.h"
#include "Dense/Enums/MatrixLayout.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Dense/Matrix/Matrix.h"
#include "Utilities/Compare.h"
#include "Utilities/Sentinel.h"
#include "Dense/Vector/Vector.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace la
{
	namespace host::kernel
	{
		template<std::floating_point RealT>
		inline void PivotedHouseholderQr(RealT* const __restrict a, RealT* const __restrict b, std::size_t* const __restrict permutation, RealT* const __restrict norms,
										 RealT* const __restrict referenceNorms, const std::size_t nRows, const std::size_t nCols, const std::size_t ldA) noexcept
		{
			const auto column = [&](const std::size_t j) noexcept { return a + j * ldA; };

			for (std::size_t j = 0; j < nCols; ++j)
			{
				permutation[j] = j;
				norms[j] = EuclideanNorm(column(j), nRows);
				referenceNorms[j] = norms[j];
			}

			const auto downdateTolerance = std::sqrt(std::numeric_limits<RealT>::epsilon());
			for (std::size_t k = 0; k < nCols; ++k)
			{
				std::size_t p = k;
				for (std::size_t j = k + 1; j < nCols; ++j)
				{
					if (norms[j] > norms[p])
						p = j;
				}
				if (p != k)
				{
					Swap(column(k), column(p), nRows);
					std::swap(permutation[k], permutation[p]);
					std::swap(norms[k], norms[p]);
					std::swap(referenceNorms[k], referenceNorms[p]);
				}

				auto* const ak = column(k);
				const auto nBelow = nRows - k - 1;
				const auto alpha = ak[k];
				const auto xNorm = (nBelow > 0) ? EuclideanNorm(ak + k + 1, nBelow) : RealT { 0 };
				if (xNorm > RealT { 0 })
				{
					const auto beta = -std::copysign(std::hypot(alpha, xNorm), alpha);
					const auto tau = (beta - alpha) / beta;
					Scale(ak + k + 1, RealT { 1 } / (alpha - beta), nBelow);
					ak[k] = beta;

					for (std::size_t j = k + 1; j < nCols; ++j)
					{
						auto* const aj = column(j);
						const auto w = tau * (aj[k] + Dot(ak + k + 1, aj + k + 1, nBelow));
						aj[k] -= w;
						ScaledMultiplyAddEqual(aj + k + 1, ak + k + 1, -w, nBelow);
					}
					const auto w = tau * (b[k] + Dot(ak + k + 1, b + k + 1, nBelow));
					b[k] -= w;
					ScaledMultiplyAddEqual(b + k + 1, ak + k + 1, -w, nBelow);
				}

				if (ak[k] < RealT { 0 })
				{
					for (std::size_t j = k; j < nCols; ++j)
						column(j)[k] = -column(j)[k];
					b[k] = -b[k];
				}

				for (std::size_t j = k + 1; j < nCols; ++j)
				{
					if (norms[j] > RealT { 0 })
					{
						const RealT ratio = column(j)[k] / norms[j];
						const RealT t = std::max(RealT { 0 }, RealT { 1 } - ratio * ratio);
						const RealT r = norms[j] / referenceNorms[j];
						if (t * r * r <= downdateTolerance)
						{
							norms[j] = (nRows - k - 1 > 0) ? EuclideanNorm(column(j) + k + 1, nRows - k - 1) : RealT { 0 };
							referenceNorms[j] = norms[j];
						}
						else
							norms[j] *= std::sqrt(t);
					}
				}
			}
		}

		template<std::floating_point RealT>
		inline void FoldDiagonal(RealT* const __restrict s, RealT* const __restrict z, RealT* const __restrict row, const RealT* const __restrict d,
								 const std::size_t n, const std::size_t ldS) noexcept
		{
			for (std::size_t j = 0; j < n; ++j)
			{
				if (d[j] <= RealT { 0 })
					continue;

				row[j] = d[j];
				for (std::size_t k = j + 1; k < n; ++k)
					row[k] = RealT { 0 };
				RealT zRow = RealT { 0 };
				for (std::size_t k = j; k < n; ++k)
				{
					if (std::abs(row[k]) <= RealT { 0 })
						continue;

					auto* const sk = s + k * ldS;
					RealT cosTheta = RealT { 0 };
					RealT sinTheta = RealT { 0 };
					GivensRotation(row[k], sk[k], cosTheta, sinTheta);
					if (n - k - 1 > 0)
						ApplyGivensRotation(sk + k + 1, row + k + 1, cosTheta, sinTheta, n - k - 1);
					ApplyGivensRotation(z[k], zRow, cosTheta, sinTheta);
				}
			}
		}

		template<std::floating_point RealT>
		constexpr void SolveUpperTriangular(RealT* const __restrict x, const RealT* const __restrict s, const std::size_t n, const std::size_t ldS) noexcept
		{
			for (std::size_t ip1 = n; ip1 > 0; --ip1)
			{
				const auto i = ip1 - 1;
				const auto* const si = s + i * ldS;
				LA_ASSUME(std::abs(si[i]) > RealT { 0 });
				const auto sum = (n - i - 1 > 0) ? Dot(si + i + 1, x + i + 1, n - i - 1) : RealT { 0 };
				x[i] = (x[i] - sum) / si[i];
			}
		}

		template<std::floating_point RealT>
		constexpr void SolveUpperTriangularTransposed(RealT* const __restrict x, const RealT* const __restrict s, const std::size_t n, const std::size_t ldS) noexcept
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				const auto* const si = s + i * ldS;
				LA_ASSUME(std::abs(si[i]) > RealT { 0 });
				x[i] /= si[i];
				if (n - i - 1 > 0)
					ScaledMultiplyAddEqual(x + i + 1, si + i + 1, -x[i], n - i - 1);
			}
		}
	}	 // namespace host::kernel


}	 // namespace la
