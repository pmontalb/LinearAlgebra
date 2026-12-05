#pragma once

#include "Routines/Host/Backend/Dense/Blas/Level3.h"
#include "Routines/Host/Kernels/Dense/Blas/Level3.h"

#include "Routines/Device/Backend/Dense/Blas/Level3.h"

#include "Dense/Enums/MatrixOperation.h"
#include "Utilities/Concepts.h"

#include <cstddef>
#include <type_traits>

namespace la
{
	template<MatrixOperation OpA = MatrixOperation::NoOp, MatrixOperation OpB = MatrixOperation::NoOp>
	inline void Multiply(IsMatrix auto&& C, const IsMatrix auto& A, const IsMatrix auto& B, const typename std::remove_cvref_t<decltype(C)>::ScalarType alpha = 1,
						 const typename std::remove_cvref_t<decltype(C)>::ScalarType beta = 0) noexcept
	{
		using CType = std::remove_cvref_t<decltype(C)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(B)>;
		static_assert(CType::ProviderValue == AType::ProviderValue);
		static_assert(CType::ProviderValue == BType::ProviderValue);

		if constexpr (IsHostObject<CType>)
			host::cblas::Multiply<OpA, OpB>(C, A, B, alpha, beta);
		else
			device::cblas::Multiply<OpA, OpB>(C, A, B, alpha, beta);
	}

	template<MatrixOperation OpA = MatrixOperation::NoOp, MatrixOperation OpB = MatrixOperation::NoOp>
	inline void BatchedMultiply(IsTensor auto&& C, const IsTensor auto& A, const IsTensor auto& B, const typename std::remove_cvref_t<decltype(C)>::ScalarType alpha = 1,
								const typename std::remove_cvref_t<decltype(C)>::ScalarType beta = 0) noexcept
	{
		using CType = std::remove_cvref_t<decltype(C)>;
		using AType = std::remove_cvref_t<decltype(A)>;
		using BType = std::remove_cvref_t<decltype(B)>;
		static_assert(CType::ProviderValue == AType::ProviderValue);
		static_assert(CType::ProviderValue == BType::ProviderValue);

		if constexpr (IsHostObject<CType>)
		{
			for (std::size_t k = 0; k < C.Slices(); ++k)
				Multiply<OpA, OpB>(C.Slice(k), A.Slice(k), B.Slice(k), alpha, beta);
		}
		else
			device::cblas::BatchedMultiply<OpA, OpB>(C, A, B, alpha, beta);
	}
}	 // namespace la
