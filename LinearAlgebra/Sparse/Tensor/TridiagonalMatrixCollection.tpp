
#include "IgnoreWarning.h"

namespace la
{
	namespace detail
	{
		// constructors
		template<typename T, Provider ProviderT>
		TridiagonalMatrixCollection<T, ProviderT>::TridiagonalMatrixCollection(const std::size_t nRows, const std::size_t nMatrices) noexcept
			: _lowerDiagonals(nRows, nMatrices), _diagonals(nRows, nMatrices), _upperDiagonals(nRows, nMatrices)
		{
			SetUp(nMatrices);
		}

		template<typename T, Provider ProviderT>
		TridiagonalMatrixCollection<T, ProviderT>::TridiagonalMatrixCollection(const TridiagonalMatrixCollection& rhs) noexcept
			: _lowerDiagonals(rhs._lowerDiagonals), _diagonals(rhs._diagonals), _upperDiagonals(rhs._upperDiagonals)
		{
			SetUp(rhs._matrices.size());
		}

		template<typename T, Provider ProviderT>
		TridiagonalMatrixCollection<T, ProviderT>::TridiagonalMatrixCollection(TridiagonalMatrixCollection&& rhs) noexcept
			: _lowerDiagonals(std::move(rhs._lowerDiagonals)), _diagonals(std::move(rhs._diagonals)), _upperDiagonals(std::move(rhs._upperDiagonals))
		{
			SetUp(rhs._matrices.size());
		}

		template<typename T, Provider ProviderT>
		TridiagonalMatrixCollection<T, ProviderT>& TridiagonalMatrixCollection<T, ProviderT>::operator=(const TridiagonalMatrixCollection& rhs) noexcept
		{
			_lowerDiagonals = rhs._lowerDiagonals;
			_diagonals = rhs._diagonals;
			_upperDiagonals = rhs._upperDiagonals;

			SetUp(rhs._matrices.size());

			return *this;
		}

		template<typename T, Provider ProviderT>
		TridiagonalMatrixCollection<T, ProviderT>& TridiagonalMatrixCollection<T, ProviderT>::operator=(TridiagonalMatrixCollection&& rhs) noexcept
		{
			_lowerDiagonals = std::move(rhs._lowerDiagonals);
			_diagonals = std::move(rhs._diagonals);
			_upperDiagonals = std::move(rhs._upperDiagonals);

			SetUp(rhs._matrices.size());

			return *this;
		}

		template<typename T, Provider ProviderT>
		void TridiagonalMatrixCollection<T, ProviderT>::SetUp(const std::size_t nMatrices) noexcept
		{
			_matrices.clear();
			_matrices.reserve(nMatrices);
			for (std::size_t i = 0; i < nMatrices; i++)
				_matrices.emplace_back(_lowerDiagonals.Column(i), _diagonals.Column(i), _upperDiagonals.Column(i));
		}

		template<typename T, Provider ProviderT>
		const Matrix<T, ProviderT>& TridiagonalMatrixCollection<T, ProviderT>::GetLowerDiagonals() const noexcept
		{
			return _lowerDiagonals;
		}
		template<typename T, Provider ProviderT>
		const Matrix<T, ProviderT>& TridiagonalMatrixCollection<T, ProviderT>::GetDiagonals() const noexcept
		{
			return _diagonals;
		}
		template<typename T, Provider ProviderT>
		const Matrix<T, ProviderT>& TridiagonalMatrixCollection<T, ProviderT>::GetUpperDiagonals() const noexcept
		{
			return _upperDiagonals;
		}

		template<typename T, Provider ProviderT>
		void TridiagonalMatrixCollection<T, ProviderT>::SetMatrix(const TridiagonalMatrix<T, ProviderT>& m, const std::size_t k) noexcept
		{
			_lowerDiagonals.Column(k) = m.GetLowerDiagonal();
			_diagonals.Column(k) = m.GetDiagonal();
			_upperDiagonals.Column(k) = m.GetUpperDiagonal();
			_matrices[k] = m;
		}

		template<typename T, Provider ProviderT>
		void TridiagonalMatrixCollection<T, ProviderT>::ToBinaryFile(const std::filesystem::path& file) const noexcept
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

		template<typename T, Provider ProviderT>
		void TridiagonalMatrixCollection<T, ProviderT>::FromBinaryFile(const std::filesystem::path& file) noexcept
		{
			const auto shape = npypp::LoadCompressedFull<std::size_t>(file.string(), "shape").data;
			const std::size_t shapeSize = shape.size();
			LA_ASSUME(shapeSize == 2);
			const auto lower = npypp::LoadCompressedFull<T>(file.string(), "lower").data;
			const auto diag = npypp::LoadCompressedFull<T>(file.string(), "diagonal").data;
			const auto upper = npypp::LoadCompressedFull<T>(file.string(), "upper").data;

			const std::size_t nRows = shape[0];
			const std::size_t nMatrices = shape[1];
			_lowerDiagonals = Matrix<T, ProviderT>(nRows, nMatrices);
			_diagonals = Matrix<T, ProviderT>(nRows, nMatrices);
			_upperDiagonals = Matrix<T, ProviderT>(nRows, nMatrices);
			if (nRows > 0 && nMatrices > 0)
			{
				_lowerDiagonals.CopyFrom(lower);
				_diagonals.CopyFrom(diag);
				_upperDiagonals.CopyFrom(upper);
			}
			SetUp(nMatrices);
		}

	}	 // namespace detail

	template<typename T, Provider ProviderT>
	InterleavedTridiagonalMatrices<T, ProviderT>::InterleavedTridiagonalMatrices(const StridedTridiagonalMatrices<T, ProviderT>& rhs) noexcept : detail::TridiagonalMatrixCollection<T, ProviderT>(rhs)
	{
		Transpose();
	}
	template<typename T, Provider ProviderT>
	InterleavedTridiagonalMatrices<T, ProviderT>::InterleavedTridiagonalMatrices(StridedTridiagonalMatrices<T, ProviderT>&& rhs) noexcept
		: detail::TridiagonalMatrixCollection<T, ProviderT>(std::move(rhs))
	{
		Transpose();
	}
	template<typename T, Provider ProviderT>
	InterleavedTridiagonalMatrices<T, ProviderT>& InterleavedTridiagonalMatrices<T, ProviderT>::operator=(const StridedTridiagonalMatrices<T, ProviderT>& rhs) noexcept
	{
		detail::TridiagonalMatrixCollection<T, ProviderT>::operator=(rhs);
		Transpose();
		return *this;
	}
	template<typename T, Provider ProviderT>
	InterleavedTridiagonalMatrices<T, ProviderT>& InterleavedTridiagonalMatrices<T, ProviderT>::operator=(StridedTridiagonalMatrices<T, ProviderT>&& rhs) noexcept
	{
		detail::TridiagonalMatrixCollection<T, ProviderT>::operator=(std::move(rhs));
		Transpose();
		return *this;
	}

	template<typename T, Provider ProviderT>
	void InterleavedTridiagonalMatrices<T, ProviderT>::Transpose() noexcept
	{
		this->_lowerDiagonals.Transpose();
		this->_diagonals.Transpose();
		this->_upperDiagonals.Transpose();
		this->SetUp(this->Matrices());
	}
}	 // namespace la
