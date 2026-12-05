#pragma once

#include "Utilities/Assert.h"

#include "Dense/Vector/Vector.h"
#include "Routines/Host/Backend/Sparse/Lapack/Pardiso.h"
#include "Sparse/Matrix/SparseMatrix.h"

#ifndef LA_USE_MKL
	#error "Only MKL PARDISO is supported at the moment"
#endif

namespace la
{
	template<typename T, MemoryDomain DomainT = MemoryDomain::Host>
	class PardisoLuSparseSolver final
	{
		static_assert(DomainT == MemoryDomain::Host, "PardisoLuSparseSolver requires MemoryDomain::Host");

	public:
		PardisoLuSparseSolver() = default;
		PardisoLuSparseSolver(const PardisoLuSparseSolver&) = delete;
		PardisoLuSparseSolver(PardisoLuSparseSolver&&) = default;
		PardisoLuSparseSolver& operator=(const PardisoLuSparseSolver&) = delete;
		PardisoLuSparseSolver& operator=(PardisoLuSparseSolver&&) = default;
		~PardisoLuSparseSolver() noexcept
		{
			if (_permutations.Size() > 0)
				_context.TearDown(_permutations.Data(), _permutations.Size());
		}

		bool Precompute(const SparseMatrix<T, DomainT>& A) noexcept
		{
			LA_ASSUME(!A.Empty());
			if (_permutations.Size() > 0)
				_context.TearDown(_permutations.Data(), _permutations.Size());
			_matrix = A.View();
			_permutations = Vector<int, DomainT>(A.Rows(), 0);

			return _context.Factor(_matrix.ValuesData(), _matrix.InnerIndicesData(), _matrix.OuterPointersData(), _matrix.Rows(), _permutations.Data());
		}

		[[nodiscard]] Matrix<T, DomainT> Solve(const MatrixView<const T, DomainT>& b) noexcept
		{
			Matrix<T, DomainT> x(b.Rows(), b.Cols());
			if (!Solve(x, b))
			{
				// LCOV_EXCL_START
				LA_FAIL();
				x = {};
				// LCOV_EXCL_STOP
			}
			return x;
		}

		bool Solve(Matrix<T, DomainT>& x, const MatrixView<const T, DomainT>& b) noexcept
		{
			LA_ASSUME(!x.Empty());
			LA_ASSUME(!b.Empty());
			LA_ASSUME(x.Rows() == b.Rows());
			LA_ASSUME(x.Cols() == b.Cols());
			if (!_context.IsConfigured())
				return false;

			const auto nRows = b.Rows();
			const std::size_t nCols = b.Cols();
			if (nCols == 1 || (b.LeadingDimension() == nRows && x.LeadingDimension() == nRows))
				return _context.Solve(_matrix.ValuesData(), _matrix.InnerIndicesData(), _matrix.OuterPointersData(), _matrix.Rows(), b.Data(), nCols, x.Data(),
									  _permutations.Data());

			std::vector<T> packedB(nRows * nCols);
			std::vector<T> packedX(nRows * nCols);
			for (std::size_t j = 0; j < nCols; ++j)
				std::memcpy(packedB.data() + j * nRows, b.Data() + j * b.LeadingDimension(), nRows * sizeof(T));

			const bool ok = _context.Solve(_matrix.ValuesData(), _matrix.InnerIndicesData(), _matrix.OuterPointersData(), _matrix.Rows(), packedB.data(), nCols, packedX.data(),
										   _permutations.Data());
			if (ok)
			{
				for (std::size_t j = 0; j < nCols; ++j)
					std::memcpy(x.Data() + j * x.LeadingDimension(), packedX.data() + j * nRows, nRows * sizeof(T));
			}
			return ok;
		}

	private:
		la::routines::host::mkl::PardisoContext<T> _context {};
		Vector<int, DomainT> _permutations {};
		SparseMatrixView<const T, DomainT, SparseFormat::CSR> _matrix {};
	};
}	 // namespace la
