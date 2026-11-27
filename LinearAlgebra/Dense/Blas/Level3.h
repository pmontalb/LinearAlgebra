#pragma once

#include "Routines/Host/Backend/Dense/Blas/Level3.h"
#include "Utilities/Concepts.h"
#include "../Enums/MatrixOperation.h"
#include "Routines/Host/Kernels/Dense/Blas/Level3.h"

#include <type_traits>

namespace la
{
	template<MatrixOperation OpA = MatrixOperation::NoOp, MatrixOperation OpB = MatrixOperation::NoOp>
	inline void Multiply(IsMatrix auto&& C, const IsMatrix auto& A, const IsMatrix auto& B, const typename std::remove_cvref_t<decltype(C)>::ScalarType alpha = 1,
						 const typename std::remove_cvref_t<decltype(C)>::ScalarType beta = 0) noexcept
	{
		using CType = std::remove_cvref_t<decltype(C)>;
		static_assert(CType::IsMutable);
		if constexpr (IsHostObject<CType>)
		{
#if defined(LA_FORCE_KERNEL_L3)
			host::kernel::Multiply<OpA, OpB>(C, A, B, alpha, beta);
#else
			host::cblas::Multiply<OpA, OpB>(C, A, B, alpha, beta);
#endif
		}
		else
		{
			device::cblas::Multiply<OpA, OpB>(C, A, B, alpha, beta);
		}
	}

	template<MatrixOperation OpA = MatrixOperation::NoOp, MatrixOperation OpB = MatrixOperation::NoOp>
	inline void BatchedMultiply(IsTensor auto&& C, const IsTensor auto& A, const IsTensor auto& B, const typename std::remove_cvref_t<decltype(C)>::ScalarType alpha = 1,
								const typename std::remove_cvref_t<decltype(C)>::ScalarType beta = 0) noexcept
	{
		using CType = std::remove_cvref_t<decltype(C)>;
		static_assert(CType::IsMutable);
		if constexpr (IsHostObject<CType>)
		{
			for (std::size_t k = 0; k < C.Slices(); ++k)
				Multiply<OpA, OpB>(C.Slice(k), A.Slice(k), B.Slice(k), alpha, beta);
		}
		else
		{
			A.BatchedMultiply(C, B, OpA, OpB, alpha, beta);
		}
	}
}	 // namespace la
