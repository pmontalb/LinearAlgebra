
#include "IgnoreWarning.h"

namespace la
{
	// constructors
	template<typename T, Provider ProviderT>
	TridiagonalMatrix<T, ProviderT>::TridiagonalMatrix(const std::vector<Row>& rows) noexcept
	{
		std::vector<T> lowerDiagonal(rows.size());
		std::vector<T> diagonal(rows.size());
		std::vector<T> upperDiagonal(rows.size());

		for (std::size_t i = 0; i < rows.size(); ++i)
		{
			lowerDiagonal[i] = rows[i].low;
			diagonal[i] = rows[i].diag;
			upperDiagonal[i] = rows[i].high;
		}

		_lowerDiagonal = Vector<T, ProviderT>(lowerDiagonal);
		_diagonal = Vector<T, ProviderT>(diagonal);
		_upperDiagonal = Vector<T, ProviderT>(upperDiagonal);

		SyncBuffers();
	}

	template<typename T, Provider ProviderT>
	template<typename LowerDiag, typename MainDiag, typename UpperDiag>
	TridiagonalMatrix<T, ProviderT>::TridiagonalMatrix(LowerDiag&& lowerDiagonal, MainDiag&& mainDiagonal, UpperDiag&& upperDiagonal) noexcept
		: _lowerDiagonal(std::forward<LowerDiag>(lowerDiagonal)), _diagonal(std::forward<MainDiag>(mainDiagonal)), _upperDiagonal(std::forward<UpperDiag>(upperDiagonal))
	{
		assert(_lowerDiagonal.Size() == _diagonal.Size());
		assert(_upperDiagonal.Size() == _diagonal.Size());

		SyncBuffers();
	}

	template<typename T, Provider ProviderT>
	TridiagonalMatrix<T, ProviderT>::TridiagonalMatrix(const TridiagonalMatrix& rhs) noexcept
		: _lowerDiagonal(rhs._lowerDiagonal), _diagonal(rhs._diagonal), _upperDiagonal(rhs._upperDiagonal)
	{
		SyncBuffers();
	}

	template<typename T, Provider ProviderT>
	TridiagonalMatrix<T, ProviderT>::TridiagonalMatrix(TridiagonalMatrix&& rhs) noexcept
		: _lowerDiagonal(std::move(rhs._lowerDiagonal)), _diagonal(std::move(rhs._diagonal)), _upperDiagonal(std::move(rhs._upperDiagonal))
	{
		SyncBuffers();
	}

	template<typename T, Provider ProviderT>
	TridiagonalMatrix<T, ProviderT>& TridiagonalMatrix<T, ProviderT>::operator=(const TridiagonalMatrix& rhs) noexcept
	{
		_lowerDiagonal = rhs._lowerDiagonal;
		_diagonal = rhs._diagonal;
		_upperDiagonal = rhs._upperDiagonal;

		SyncBuffers();

		return *this;
	}

	template<typename T, Provider ProviderT>
	TridiagonalMatrix<T, ProviderT>& TridiagonalMatrix<T, ProviderT>::operator=(TridiagonalMatrix&& rhs) noexcept
	{
		_lowerDiagonal = std::move(rhs._lowerDiagonal);
		_diagonal = std::move(rhs._diagonal);
		_upperDiagonal = std::move(rhs._upperDiagonal);

		SyncBuffers();

		return *this;
	}

	template<typename T, Provider ProviderT>
	TridiagonalMatrix<T, ProviderT>& TridiagonalMatrix<T, ProviderT>::MakeIdentity() noexcept
	{
		static constexpr Row row { T(0), T(1), T(0) };
		*this = TridiagonalMatrix<T, ProviderT>(std::vector<Row>(Rows(), row));

		return *this;
	}

	template<typename T, Provider ProviderT>
	void TridiagonalMatrix<T, ProviderT>::SyncBuffers() noexcept
	{
		_buffer.lowerDiagonal = _lowerDiagonal.GetBuffer();
		_buffer.diagonal = _diagonal.GetBuffer();
		_buffer.upperDiagonal = _upperDiagonal.GetBuffer();
	}

	template<typename T, Provider ProviderT>
	std::vector<T> TridiagonalMatrix<T, ProviderT>::Get() const noexcept
	{
		std::vector<T> ret(Rows() * Cols());

		auto lowerDiag = _lowerDiagonal.Get();
		auto diag = _diagonal.Get();
		auto upperDiag = _upperDiagonal.Get();

		ret[0 + 0 * Rows()] = diag.front();
		ret[0 + 1 * Rows()] = upperDiag.front();
		for (std::size_t i = 1; i < diag.size() - 1; ++i)
		{
			ret[i + (i - 1) * Rows()] = lowerDiag[i];
			ret[i + (i + 0) * Rows()] = diag[i];
			ret[i + (i + 1) * Rows()] = upperDiag[i];
		}
		ret[Rows() - 1 + (Cols() - 2) * Rows()] = lowerDiag.back();
		ret[Rows() - 1 + (Cols() - 1) * Rows()] = diag.back();

		return ret;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> TridiagonalMatrix<T, ProviderT>::AsDense() const noexcept
	{
		return Matrix<T, ProviderT>{ Get(), Rows(), Cols() };
	}

	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT> TridiagonalMatrix<T, ProviderT>::AsSparse() const noexcept
	{
		using Triple = typename SparseMatrix<T, ProviderT>::SparseKeyValueTriple;
		std::vector<Triple> triples;

		auto lowerDiag = _lowerDiagonal.Get();
		auto diag = _diagonal.Get();
		auto upperDiag = _upperDiagonal.Get();

		triples.emplace_back(0, 0, diag.front());
		triples.emplace_back(0, 1, upperDiag.front());
		for (std::size_t i = 1; i < Rows() - 1; ++i)
		{
			triples.emplace_back(i, i - 1, lowerDiag[i]);
			triples.emplace_back(i, i, diag[i]);
			triples.emplace_back(i, i + 1, upperDiag[i]);
		}
		triples.emplace_back(Rows() - 1, Rows() - 2, lowerDiag.back());
		triples.emplace_back(Rows() - 1 , Rows() - 1, diag.back());
		return SparseMatrix<T, ProviderT>{ triples, Rows(), Cols() };
	}

	template<typename T, Provider ProviderT>
	const Vector<T, ProviderT>& TridiagonalMatrix<T, ProviderT>::GetLowerDiagonal() const noexcept
	{
		return _lowerDiagonal;
	}
	template<typename T, Provider ProviderT>
	const Vector<T, ProviderT>& TridiagonalMatrix<T, ProviderT>::GetDiagonal() const noexcept
	{
		return _diagonal;
	}
	template<typename T, Provider ProviderT>
	const Vector<T, ProviderT>& TridiagonalMatrix<T, ProviderT>::GetUpperDiagonal() const noexcept
	{
		return _upperDiagonal;
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> TridiagonalMatrix<T, ProviderT>::Dot(const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha, const T beta) const noexcept
	{
		Vector<T, ProviderT> ret(Rows());
		Dot(ret, rhs, lhsOperation, alpha, beta);
		return ret;
	}
	template<typename T, Provider ProviderT>
	void TridiagonalMatrix<T, ProviderT>::Dot(Vector<T, ProviderT>& out, const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha, const T beta) const noexcept
	{
		detail::Buffer<ProviderT, Domain>::Dot(out.GetBuffer(), _buffer, rhs.GetBuffer(), lhsOperation, alpha, beta);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> TridiagonalMatrix<T, ProviderT>::Multiply(const Matrix<T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha, const T beta) const noexcept
	{
		std::size_t nRows = 0;
		if (lhsOperation == MatrixOperation::None)
			nRows = Rows();
		else
			nRows = Cols();

		Matrix<T, ProviderT> ret(nRows, rhs.Cols());
		Multiply(ret, rhs, lhsOperation, alpha, beta);

		return ret;
	}
	template<typename T, Provider ProviderT>
	void TridiagonalMatrix<T, ProviderT>::Multiply(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha, const T beta) const noexcept
	{
		detail::Buffer<ProviderT, Domain>::Multiply(out.GetBuffer(), _buffer, rhs.GetBuffer(), lhsOperation, alpha, beta);
	}

	// static API
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator*(const TridiagonalMatrix<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept
	{
		return lhs.Dot(rhs);
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> operator*(const TridiagonalMatrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept
	{
		return lhs.Multiply(rhs);
	}
}	 // namespace la
