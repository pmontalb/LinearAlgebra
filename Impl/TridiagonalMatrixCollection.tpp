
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
				_matrices.emplace_back(_lowerDiagonals.Column(i).GetBuffer(), _diagonals.Column(i).GetBuffer(), _upperDiagonals.Column(i).GetBuffer());

			SynchronizePointers();
		}

		template<typename T, Provider ProviderT>
		void TridiagonalMatrixCollection<T, ProviderT>::SynchronizePointers() noexcept
		{
			_buffer.lowerDiagonal = _lowerDiagonals.GetBuffer();
			_buffer.diagonal = _diagonals.GetBuffer();
			_buffer.upperDiagonal = _upperDiagonals.GetBuffer();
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
			SynchronizePointers();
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
	}
	template<typename T, Provider ProviderT>
	InterleavedTridiagonalMatrices<T, ProviderT>& InterleavedTridiagonalMatrices<T, ProviderT>::operator=(StridedTridiagonalMatrices<T, ProviderT>&& rhs) noexcept
	{
		detail::TridiagonalMatrixCollection<T, ProviderT>::operator=(std::move(rhs));
		Transpose();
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
