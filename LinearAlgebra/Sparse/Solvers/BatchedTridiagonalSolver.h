#pragma once

#include "Dense/Matrix/Matrix.h"
#include "Dense/Vector/Vector.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Device/Backend/Sparse/Lapack/TridiagonalSolver.h"
#include "Routines/Host/Kernels/Sparse/Lapack/BatchedTridiagonalSolver.h"
#include "Sparse/Matrix/TridiagonalMatrix.h"
#include "Sparse/Tensor/TridiagonalMatrixCollection.h"
#include "Utilities/Assert.h"
#include "Utilities/Concepts.h"

#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace la
{
	template<std::floating_point T, MemoryDomain DomainT = defaultMemoryDomain>
	class BatchedTridiagonalSolver final
	{
	public:
		BatchedTridiagonalSolver() noexcept = default;
		explicit BatchedTridiagonalSolver(const StridedTridiagonalMatrices<T, DomainT>& A) noexcept { Precompute(A); }

		BatchedTridiagonalSolver(const BatchedTridiagonalSolver&) = delete;
		BatchedTridiagonalSolver& operator=(const BatchedTridiagonalSolver&) = delete;
		BatchedTridiagonalSolver(BatchedTridiagonalSolver&&) = delete;
		BatchedTridiagonalSolver& operator=(BatchedTridiagonalSolver&&) = delete;

		~BatchedTridiagonalSolver() noexcept { ReleaseWorkBuffer(); }

		bool Precompute(const StridedTridiagonalMatrices<T, DomainT>& A) noexcept
		{
			ReleaseWorkBuffer();
			_nRows = A.Rows();
			_nBatches = A.Matrices();
			LA_ASSUME(_nRows >= 1);
			LA_ASSUME(_nBatches >= 1);

			if constexpr (OnHost<DomainT>())
			{
				const auto& lowerMat = A.GetLowerDiagonals();
				const auto& diagMat = A.GetDiagonals();
				const auto& upperMat = A.GetUpperDiagonals();

				const auto total = _nRows * _nBatches;
				_lowerFactored.resize(total);
				_invDiagFactored.resize(total);
				_upperOverDiagFactored.resize(total);
				_tileScratch.resize(_nRows * simd::LaneCount<T>());

				host::kernel::FactorBatched(_lowerFactored.data(), _invDiagFactored.data(), _upperOverDiagFactored.data(), lowerMat.Data(), diagMat.Data(), upperMat.Data(), _nRows,
											_nBatches, lowerMat.LeadingDimension(), diagMat.LeadingDimension(), upperMat.LeadingDimension());
			}
			else
			{
				_lower = A.GetLowerDiagonals().Data();
				_diag = A.GetDiagonals().Data();
				_upper = A.GetUpperDiagonals().Data();
			}
			return true;
		}

		bool Factor(const StridedTridiagonalMatrices<T, DomainT>& A) noexcept { return Precompute(A); }

		template<IsColumnWiseMatrix MatT>
		bool SolveInPlace(MatT&& x) const noexcept
		{
			LA_ASSUME(x.Rows() == _nRows);
			LA_ASSUME(x.Cols() == _nBatches);
			if constexpr (OnHost<DomainT>())
			{
				host::kernel::SolveBatchedColumnWise(x.Data(), _lowerFactored.data(), _invDiagFactored.data(), _upperOverDiagFactored.data(), _tileScratch.data(), _nRows, _nBatches,
													 x.LeadingDimension());
				return true;
			}
			else
			{
#ifdef LA_USE_CUDA
				LA_CUDA_CHECK(la::routines::cuda::BatchedTridiagonalSolver(x.Data(), x.Rows(), x.Cols(), x.LeadingDimension(), _lower, _diag, _upper, _workPtr, _workSize,
																		  MatrixOperation::None));
				return true;
#else
				LA_FAIL();
				return false;
#endif
			}
		}

		template<IsColumnWiseMatrix OutMatT, IsColumnWiseMatrix InMatT>
		bool Solve(OutMatT&& x, const InMatT& b) const noexcept
		{
			x.CopyFrom(b);
			return SolveInPlace(x);
		}

		[[nodiscard]] Matrix<T, DomainT> Solve(const Matrix<T, DomainT>& b) const noexcept
		{
			Matrix<T, DomainT> x(b.Rows(), b.Cols());
			if (!Solve(x, b))
			// LCOV_EXCL_START
			{
				LA_FAIL();
				x = {};
			}
			// LCOV_EXCL_STOP
			return x;
		}

	private:
		void ReleaseWorkBuffer() noexcept
		{
			if constexpr (OnDevice<DomainT>())
			{
#ifdef LA_USE_CUDA
				if (_workPtr != 0x0)
				{
					// NOLINTNEXTLINE
					auto* ptr = reinterpret_cast<T*>(_workPtr);
					la::routines::cuda::Free(ptr);
					_workPtr = 0x0;
					_workSize = 0;
				}
#endif
			}
		}

		std::size_t _nRows = 0;
		std::size_t _nBatches = 0;

		// Host factored storage (row-major nRows x nBatches for SIMD across batches)
		std::vector<T> _lowerFactored {};
		std::vector<T> _invDiagFactored {};
		std::vector<T> _upperOverDiagFactored {};
		mutable std::vector<T> _tileScratch {};

		// Device pointers & workspace
		const T* _lower = nullptr;
		const T* _diag = nullptr;
		const T* _upper = nullptr;
		mutable std::uintptr_t _workPtr = 0x0;
		mutable std::size_t _workSize = 0;
	};
}	 // namespace la
