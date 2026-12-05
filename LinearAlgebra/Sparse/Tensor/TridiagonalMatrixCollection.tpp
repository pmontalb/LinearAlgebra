
#include "IgnoreWarning.h"

namespace la
{
	namespace detail
	{
		// constructors
		template<typename T, MemoryDomain DomainT>
		TridiagonalMatrixCollection<T, DomainT>::TridiagonalMatrixCollection(const std::size_t nRows, const std::size_t nMatrices) noexcept
			: _lowerDiagonals(nRows, nMatrices), _diagonals(nRows, nMatrices), _upperDiagonals(nRows, nMatrices)
		{
			SetUp(nMatrices);
		}

		template<typename T, MemoryDomain DomainT>
		TridiagonalMatrixCollection<T, DomainT>::TridiagonalMatrixCollection(const TridiagonalMatrixCollection& rhs) noexcept
			: _lowerDiagonals(rhs._lowerDiagonals), _diagonals(rhs._diagonals), _upperDiagonals(rhs._upperDiagonals)
		{
			SetUp(rhs._matrices.size());
		}

		template<typename T, MemoryDomain DomainT>
		TridiagonalMatrixCollection<T, DomainT>::TridiagonalMatrixCollection(TridiagonalMatrixCollection&& rhs) noexcept
			: _lowerDiagonals(std::move(rhs._lowerDiagonals)), _diagonals(std::move(rhs._diagonals)), _upperDiagonals(std::move(rhs._upperDiagonals))
		{
			SetUp(rhs._matrices.size());
		}

		template<typename T, MemoryDomain DomainT>
		TridiagonalMatrixCollection<T, DomainT>& TridiagonalMatrixCollection<T, DomainT>::operator=(const TridiagonalMatrixCollection& rhs) noexcept
		{
			_lowerDiagonals = rhs._lowerDiagonals;
			_diagonals = rhs._diagonals;
			_upperDiagonals = rhs._upperDiagonals;

			SetUp(rhs._matrices.size());

			return *this;
		}

		template<typename T, MemoryDomain DomainT>
		TridiagonalMatrixCollection<T, DomainT>& TridiagonalMatrixCollection<T, DomainT>::operator=(TridiagonalMatrixCollection&& rhs) noexcept
		{
			_lowerDiagonals = std::move(rhs._lowerDiagonals);
			_diagonals = std::move(rhs._diagonals);
			_upperDiagonals = std::move(rhs._upperDiagonals);

			SetUp(rhs._matrices.size());

			return *this;
		}

		template<typename T, MemoryDomain DomainT>
		void TridiagonalMatrixCollection<T, DomainT>::SetUp(const std::size_t nMatrices) noexcept
		{
			_matrices.clear();
			_matrices.reserve(nMatrices);
			for (std::size_t i = 0; i < nMatrices; i++)
				_matrices.emplace_back(_lowerDiagonals.Column(i), _diagonals.Column(i), _upperDiagonals.Column(i));
		}

		template<typename T, MemoryDomain DomainT>
		const Matrix<T, DomainT>& TridiagonalMatrixCollection<T, DomainT>::GetLowerDiagonals() const noexcept
		{
			return _lowerDiagonals;
		}
		template<typename T, MemoryDomain DomainT>
		const Matrix<T, DomainT>& TridiagonalMatrixCollection<T, DomainT>::GetDiagonals() const noexcept
		{
			return _diagonals;
		}
		template<typename T, MemoryDomain DomainT>
		const Matrix<T, DomainT>& TridiagonalMatrixCollection<T, DomainT>::GetUpperDiagonals() const noexcept
		{
			return _upperDiagonals;
		}

		template<typename T, MemoryDomain DomainT>
		void TridiagonalMatrixCollection<T, DomainT>::SetMatrix(const TridiagonalMatrix<T, DomainT>& m, const std::size_t k) noexcept
		{
			_lowerDiagonals.Column(k) = m.GetLowerDiagonal();
			_diagonals.Column(k) = m.GetDiagonal();
			_upperDiagonals.Column(k) = m.GetUpperDiagonal();
			_matrices[k] = m;
		}

		template<typename T, MemoryDomain DomainT>
		void TridiagonalMatrixCollection<T, DomainT>::ToBinaryFile(const std::filesystem::path& file) const noexcept
		{
			const std::vector<std::size_t> shape { Rows(), Matrices() };
			const auto lower = (Rows() > 0 && Matrices() > 0) ? _lowerDiagonals.Get() : std::vector<T> {};
			const auto diag = (Rows() > 0 && Matrices() > 0) ? _diagonals.Get() : std::vector<T> {};
			const auto upper = (Rows() > 0 && Matrices() > 0) ? _upperDiagonals.Get() : std::vector<T> {};
			npypp::SaveCompressed(file.string(), "shape", shape, { shape.size() }, "w");
			npypp::SaveCompressed(file.string(), "lower", lower, { Rows(), Matrices() }, "a");
			npypp::SaveCompressed(file.string(), "diagonal", diag, { Rows(), Matrices() }, "a");
			npypp::SaveCompressed(file.string(), "upper", upper, { Rows(), Matrices() }, "a");
		}

		template<typename T, MemoryDomain DomainT>
		void TridiagonalMatrixCollection<T, DomainT>::FromBinaryFile(const std::filesystem::path& file) noexcept
		{
			const auto shape = npypp::LoadCompressedFull<std::size_t>(file.string(), "shape").data;
			const std::size_t shapeSize = shape.size();
			LA_ASSUME(shapeSize == 2);
			const auto lower = npypp::LoadCompressedFull<T>(file.string(), "lower").data;
			const auto diag = npypp::LoadCompressedFull<T>(file.string(), "diagonal").data;
			const auto upper = npypp::LoadCompressedFull<T>(file.string(), "upper").data;

			const auto nRows = shape[0];
			const std::size_t nMatrices = shape[1];
			_lowerDiagonals = Matrix<T, DomainT>(nRows, nMatrices);
			_diagonals = Matrix<T, DomainT>(nRows, nMatrices);
			_upperDiagonals = Matrix<T, DomainT>(nRows, nMatrices);
			if (nRows > 0 && nMatrices > 0)
			{
				_lowerDiagonals.CopyFrom(lower);
				_diagonals.CopyFrom(diag);
				_upperDiagonals.CopyFrom(upper);
			}
			SetUp(nMatrices);
		}

	}	 // namespace detail

	template<typename T, MemoryDomain DomainT>
	InterleavedTridiagonalMatrices<T, DomainT>::InterleavedTridiagonalMatrices(const StridedTridiagonalMatrices<T, DomainT>& rhs) noexcept : detail::TridiagonalMatrixCollection<T, DomainT>(rhs)
	{
		Transpose();
	}
	template<typename T, MemoryDomain DomainT>
	InterleavedTridiagonalMatrices<T, DomainT>::InterleavedTridiagonalMatrices(StridedTridiagonalMatrices<T, DomainT>&& rhs) noexcept
		: detail::TridiagonalMatrixCollection<T, DomainT>(std::move(rhs))
	{
		Transpose();
	}
	template<typename T, MemoryDomain DomainT>
	InterleavedTridiagonalMatrices<T, DomainT>& InterleavedTridiagonalMatrices<T, DomainT>::operator=(const StridedTridiagonalMatrices<T, DomainT>& rhs) noexcept
	{
		detail::TridiagonalMatrixCollection<T, DomainT>::operator=(rhs);
		Transpose();
		return *this;
	}
	template<typename T, MemoryDomain DomainT>
	InterleavedTridiagonalMatrices<T, DomainT>& InterleavedTridiagonalMatrices<T, DomainT>::operator=(StridedTridiagonalMatrices<T, DomainT>&& rhs) noexcept
	{
		detail::TridiagonalMatrixCollection<T, DomainT>::operator=(std::move(rhs));
		Transpose();
		return *this;
	}

	template<typename T, MemoryDomain DomainT>
	void InterleavedTridiagonalMatrices<T, DomainT>::Transpose() noexcept
	{
		this->_lowerDiagonals.Transpose();
		this->_diagonals.Transpose();
		this->_upperDiagonals.Transpose();
		this->SetUp(this->Matrices());
	}
}	 // namespace la
