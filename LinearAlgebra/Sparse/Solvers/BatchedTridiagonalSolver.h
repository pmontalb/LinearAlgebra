#pragma once

#include "Dense/Vector/Vector.h"
#include "Sparse/Matrix/TridiagonalMatrix.h"
#include "Sparse/Tensor/TridiagonalMatrixCollection.h"

#include <cstddef>
#include <cstdint>

#ifndef LA_USE_CUDA
	#error "Only CUDA Batched Thomas Algorithm is supported at the moment"
#endif

namespace la
{
	template<typename T, Provider ProviderT>
	class BatchedTridiagonalSolver final
	{
	public:
		BatchedTridiagonalSolver() noexcept = default;
		BatchedTridiagonalSolver(const BatchedTridiagonalSolver&) = delete;
		BatchedTridiagonalSolver& operator=(const BatchedTridiagonalSolver&) = delete;

		~BatchedTridiagonalSolver() noexcept { ReleaseWorkBuffer(); }

		bool Precompute(const StridedTridiagonalMatrices<T, ProviderT>& A) noexcept
		{
			ReleaseWorkBuffer();
			_lower = A.GetLowerDiagonals().Data();
			_diag = A.GetDiagonals().Data();
			_upper = A.GetUpperDiagonals().Data();
			return true;
		}

		bool SolveInPlace(Matrix<T, ProviderT>& x) noexcept
		{
			la::routines::BatchedTridiagonalSolver<ProviderT>(x.Data(), x.Rows(), x.Cols(), x.LeadingDimension(), _lower, _diag, _upper, _workPtr, _workSize,
															  MatrixOperation::None);
			return true;
		}
		bool Solve(Matrix<T, ProviderT>& x, const Matrix<T, ProviderT>& b) noexcept
		{
			x = b;
			return SolveInPlace(x);
		}
		[[nodiscard]] Matrix<T, ProviderT> Solve(const Matrix<T, ProviderT>& b) noexcept
		{
			Matrix<T, ProviderT> x(b.Rows(), b.Cols());
			if (!Solve(x, b))
			{
				// LCOV_EXCL_START
				assert(false);
				x = {};
				// LCOV_EXCL_STOP
			}

			return x;
		}

	private:
		void ReleaseWorkBuffer() noexcept
		{
			if constexpr (OnDevice<ProviderT>())
			{
				if (_workPtr != 0x0)
				{
					// NOLINTNEXTLINE
					auto* ptr = reinterpret_cast<T*>(_workPtr);
					la::routines::Free<ProviderT>(ptr);
					_workPtr = 0x0;
					_workSize = 0;
				}
			}
		}

		const T* _lower = nullptr;
		const T* _diag = nullptr;
		const T* _upper = nullptr;
		std::uintptr_t _workPtr = 0x0;
		std::size_t _workSize = 0;
	};
}	 // namespace la
