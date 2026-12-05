#pragma once

#include "../../Utilities/Concepts.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Device/Kernels/Sparse/Lapack/TridiagonalSolver.h"
#include "Routines/Host/Kernels/Sparse/Lapack/ThomasTridiagonalSolver.h"
#include "Dense/Matrix/Matrix.h"
#include <Simd.h>
#include "Sparse/Matrix/TridiagonalMatrix.h"
#include "Dense/Vector/Vector.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <type_traits>

namespace la
{
	template<std::floating_point RealT = double, MemoryDomain DomainT = MemoryDomain::Host>
	class ThomasTridiagonalSolver
	{
	public:
		ThomasTridiagonalSolver() noexcept = default;
		explicit ThomasTridiagonalSolver(const TridiagonalMatrix<RealT, DomainT>& matrix) noexcept : _matrix(&matrix), _scratch(OnHost<DomainT>() ? matrix : TridiagonalMatrix<RealT, DomainT> {}) {}

		~ThomasTridiagonalSolver() = default;
		ThomasTridiagonalSolver(const ThomasTridiagonalSolver&) = delete;
		ThomasTridiagonalSolver(ThomasTridiagonalSolver&&) = default;
		ThomasTridiagonalSolver& operator=(const ThomasTridiagonalSolver&) = delete;
		ThomasTridiagonalSolver& operator=(ThomasTridiagonalSolver&&) = delete;

		bool Factor(const TridiagonalMatrix<RealT, DomainT>& matrix) noexcept
		{
			_matrix = &matrix;
			Factor();
			return true;
		}

		void Factor() noexcept
		{
			LA_ASSUME(_matrix != nullptr);
			if constexpr (OnHost<DomainT>())
			{
				_scratch = *_matrix;
				auto& lower = const_cast<Vector<RealT, DomainT>&>(_scratch.GetLowerDiagonal());
				auto& diag = const_cast<Vector<RealT, DomainT>&>(_scratch.GetDiagonal());
				auto& upper = const_cast<Vector<RealT, DomainT>&>(_scratch.GetUpperDiagonal());
				host::kernel::Factor(lower.Data(), diag.Data(), upper.Data(), diag.Size());
			}
			else
			{
				if (_workBuffer.Size() < _matrix->Rows())
					_workBuffer = Vector<RealT, DomainT>(_matrix->Rows());
			}
		}

		[[nodiscard]] bool Solve(auto&& X) const noexcept
		{
			using XT = std::decay_t<decltype(X)>;
			static_assert(IsColumnWiseMatrix<XT> || IsRowWiseMatrix<XT> || IsVector<XT>);
			if constexpr (!OnHost<DomainT>())
			{
				LA_ASSUME(_matrix != nullptr);
				if constexpr (IsVector<XT>)
				{
					Vector<RealT, DomainT> rhs(X);
					return Solve(X, rhs);
				}
				else
				{
					ColumnWiseMatrix<RealT, DomainT> rhs(X);
					return Solve(X, rhs);
				}
			}
			else
			{
				const auto& lower = _scratch.GetLowerDiagonal();
				const auto& invDiag = _scratch.GetDiagonal();
				const auto& upperOverDiag = _scratch.GetUpperDiagonal();

				if constexpr (IsRowWiseMatrix<XT>)
				{
					if constexpr (simd::LaneCount<RealT>() == 1)
					{
						for (std::size_t j = 0; j < X.Cols(); ++j)
							host::kernel::SolveScalar(std::next(X.Data(), static_cast<std::ptrdiff_t>(j)), lower.Data(), invDiag.Data(), upperOverDiag.Data(),
													  invDiag.Size(), X.LeadingDimension());
					}
					else
						host::kernel::SolveRowWise(X.Data(), lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size(), X.Cols(), X.Cols(), X.LeadingDimension());
				}
				else if constexpr (simd::LaneCount<RealT>() == 1 || (IsVector<XT> && !IsColumnWiseMatrix<XT>))
				{
					if constexpr (!IsVector<XT> && IsColumnWiseMatrix<XT>)
					{
						for (std::size_t j = 0; j < X.Cols(); ++j)
							host::kernel::SolveScalar(X.Column(j).Data(), lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size());
					}
					else
						host::kernel::SolveScalar(X.Data(), lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size());
				}
				else
				{
					thread_local Vector<RealT, DomainT> transposeScratch;
					const std::size_t needed = X.Rows() * simd::LaneCount<RealT>() * host::kernel::detail::optimalTiles;
					if (transposeScratch.Size() < needed)
						transposeScratch = Vector<RealT, DomainT>(needed);
					host::kernel::SolveVectorized(X.Data(), transposeScratch.Data(), lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size(), X.Cols(),
												  X.Cols(), X.LeadingDimension());
				}

				return true;
			}
		}

		[[nodiscard]] bool Solve(auto&& X, const auto& B) const noexcept
		{
			LA_ASSUME(X.Data() != B.Data());

			using XT = std::decay_t<decltype(X)>;
			using BT = std::decay_t<decltype(B)>;
			static_assert(IsColumnWiseMatrix<XT> || IsRowWiseMatrix<XT> || IsVector<XT>);
			static_assert(IsColumnWiseMatrix<BT> || IsRowWiseMatrix<BT> || IsVector<BT>);
			static_assert(IsRowWiseMatrix<XT> == IsRowWiseMatrix<BT>);
			if constexpr (!OnHost<DomainT>())
			{
				LA_ASSUME(_matrix != nullptr);
				if constexpr (IsVector<XT>)
				{
					LA_CUDA_CHECK(la::routines::cuda::ThomasAlgorithm(X.Data(), X.Size(), _matrix->GetLowerDiagonal().Data(), _matrix->GetDiagonal().Data(),
																	 _matrix->GetUpperDiagonal().Data(), B.Data(), B.Size(), _workBuffer.Data(), _matrix->Rows(), 1,
																	 MatrixOperation::None));
				}
				else
				{
					LA_CUDA_CHECK(la::routines::cuda::ThomasAlgorithm(X.Data(), X.LeadingDimension(), _matrix->GetLowerDiagonal().Data(), _matrix->GetDiagonal().Data(),
																	 _matrix->GetUpperDiagonal().Data(), B.Data(), B.LeadingDimension(), _workBuffer.Data(), X.Rows(), X.Cols(),
																	 MatrixOperation::None));
				}
				return true;
			}
			else
			{
				const auto& lower = _scratch.GetLowerDiagonal();
				const auto& invDiag = _scratch.GetDiagonal();
				const auto& upperOverDiag = _scratch.GetUpperDiagonal();

				if constexpr (IsRowWiseMatrix<XT>)
				{
					LA_ASSUME(X.Rows() == B.Rows());
					LA_ASSUME(X.Cols() == B.Cols());
					if constexpr (simd::LaneCount<RealT>() == 1)
					{
						for (std::size_t j = 0; j < X.Cols(); ++j)
							host::kernel::SolveScalar(std::next(X.Data(), static_cast<std::ptrdiff_t>(j)), std::next(B.Data(), static_cast<std::ptrdiff_t>(j)),
													  lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size(), X.LeadingDimension(), B.LeadingDimension());
					}
					else
						host::kernel::SolveRowWise(X.Data(), B.Data(), lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size(), X.Cols(), X.Cols(),
												   X.LeadingDimension(), B.LeadingDimension());
					return true;
				}
				else if constexpr (simd::LaneCount<RealT>() == 1 || (IsVector<XT> && !IsColumnWiseMatrix<XT>))
				{
					if constexpr (!IsVector<XT> && IsColumnWiseMatrix<XT>)
					{
						LA_ASSUME(X.Cols() == B.Cols());
						for (std::size_t j = 0; j < X.Cols(); ++j)
							host::kernel::SolveScalar(X.Column(j).Data(), B.Column(j).Data(), lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size());
					}
					else
						host::kernel::SolveScalar(X.Data(), B.Data(), lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size());
					return true;
				}
				else
				{
					LA_ASSUME(X.Rows() == B.Rows());
					LA_ASSUME(X.Cols() == B.Cols());
					thread_local Vector<RealT, DomainT> transposeScratch;
					const std::size_t needed = X.Rows() * simd::LaneCount<RealT>() * host::kernel::detail::optimalTiles;
					if (transposeScratch.Size() < needed)
						transposeScratch = Vector<RealT, DomainT>(needed);
					host::kernel::SolveVectorized(X.Data(), B.Data(), transposeScratch.Data(), lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size(),
												  X.Cols(), X.Cols(), X.LeadingDimension(), B.LeadingDimension());
					return true;
				}
			}
		}

		[[nodiscard]] bool FusedMultiplySolve(auto&& X, const auto& B, const TridiagonalMatrix<RealT, DomainT>& A) const noexcept
		{
			LA_ASSUME(A.Rows() >= 3);
			LA_ASSUME(X.Data() != B.Data());

			const auto& lower = _scratch.GetLowerDiagonal();
			const auto& invDiag = _scratch.GetDiagonal();
			const auto& upperOverDiag = _scratch.GetUpperDiagonal();
			LA_ASSUME(A.Rows() == invDiag.Size());

			using XT = std::decay_t<decltype(X)>;
			using BT = std::decay_t<decltype(B)>;
			static_assert(IsRowWiseMatrix<XT> || IsVector<XT>);
			static_assert(IsRowWiseMatrix<XT> == IsRowWiseMatrix<BT>);
			if constexpr (IsRowWiseMatrix<XT>)
			{
				LA_ASSUME(X.Rows() == A.Rows());
				LA_ASSUME(X.Rows() == B.Rows());
				LA_ASSUME(X.Cols() == B.Cols());
				if constexpr (simd::LaneCount<RealT>() == 1)
				{
					for (std::size_t j = 0; j < X.Cols(); ++j)
						host::kernel::FusedMultiplySolveScalar(std::next(X.Data(), static_cast<std::ptrdiff_t>(j)),
															   std::next(B.Data(), static_cast<std::ptrdiff_t>(j)), A.GetLowerDiagonal().Data(),
															   A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), lower.Data(), invDiag.Data(),
															   upperOverDiag.Data(), invDiag.Size(), X.LeadingDimension(), B.LeadingDimension());
				}
				else
					host::kernel::FusedMultiplySolveRowWise(X.Data(), B.Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(),
															A.GetUpperDiagonal().Data(), lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size(),
															X.Cols(), X.Cols(), X.LeadingDimension(), B.LeadingDimension());
			}
			else
			{
				LA_ASSUME(X.Size() == A.Rows());
				LA_ASSUME(B.Size() == A.Rows());
				host::kernel::FusedMultiplySolveScalar(X.Data(), B.Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(),
													   lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size());
			}

			return true;
		}

		[[nodiscard]] bool FusedMultiplySolve(auto&& X, const TridiagonalMatrix<RealT, DomainT>& A) const noexcept
		{
			LA_ASSUME(A.Rows() >= 3);

			const auto& lower = _scratch.GetLowerDiagonal();
			const auto& invDiag = _scratch.GetDiagonal();
			const auto& upperOverDiag = _scratch.GetUpperDiagonal();
			LA_ASSUME(A.Rows() == invDiag.Size());

			using XT = std::decay_t<decltype(X)>;
			static_assert(IsRowWiseMatrix<XT> || IsVector<XT>);
			if constexpr (IsRowWiseMatrix<XT>)
			{
				LA_ASSUME(X.Rows() == A.Rows());
				if constexpr (simd::LaneCount<RealT>() == 1)
				{
					for (std::size_t j = 0; j < X.Cols(); ++j)
						host::kernel::FusedMultiplySolveScalar(std::next(X.Data(), static_cast<std::ptrdiff_t>(j)), A.GetLowerDiagonal().Data(),
															   A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(), lower.Data(), invDiag.Data(),
															   upperOverDiag.Data(), invDiag.Size(), X.LeadingDimension());
				}
				else
					host::kernel::FusedMultiplySolveRowWise(X.Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(),
															lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size(), X.Cols(), X.Cols(),
															X.LeadingDimension());
			}
			else
			{
				LA_ASSUME(X.Size() == A.Rows());
				host::kernel::FusedMultiplySolveScalar(X.Data(), A.GetLowerDiagonal().Data(), A.GetDiagonal().Data(), A.GetUpperDiagonal().Data(),
													   lower.Data(), invDiag.Data(), upperOverDiag.Data(), invDiag.Size());
			}

			return true;
		}

	private:
		const TridiagonalMatrix<RealT, DomainT>* _matrix = nullptr;
		TridiagonalMatrix<RealT, DomainT> _scratch {};
		mutable Vector<RealT, DomainT> _workBuffer {};
	};

	template<std::floating_point RealT, MemoryDomain DomainT>
	ThomasTridiagonalSolver(const TridiagonalMatrix<RealT, DomainT>&) -> ThomasTridiagonalSolver<RealT, DomainT>;
}	 // namespace la
