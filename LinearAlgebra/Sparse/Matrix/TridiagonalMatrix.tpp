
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
	}

	template<typename T, Provider ProviderT>
	template<typename LowerDiag, typename MainDiag, typename UpperDiag>
	TridiagonalMatrix<T, ProviderT>::TridiagonalMatrix(LowerDiag&& lowerDiagonal, MainDiag&& mainDiagonal, UpperDiag&& upperDiagonal) noexcept
		: _lowerDiagonal(std::forward<LowerDiag>(lowerDiagonal)), _diagonal(std::forward<MainDiag>(mainDiagonal)), _upperDiagonal(std::forward<UpperDiag>(upperDiagonal))
	{
		LA_ASSUME(_lowerDiagonal.Size() == _diagonal.Size());
		LA_ASSUME(_upperDiagonal.Size() == _diagonal.Size());
	}

	template<typename T, Provider ProviderT>
	TridiagonalMatrix<T, ProviderT>::TridiagonalMatrix(const TridiagonalMatrix& rhs) noexcept
		: _lowerDiagonal(rhs._lowerDiagonal), _diagonal(rhs._diagonal), _upperDiagonal(rhs._upperDiagonal)
	{
	}

	template<typename T, Provider ProviderT>
	TridiagonalMatrix<T, ProviderT>::TridiagonalMatrix(TridiagonalMatrix&& rhs) noexcept
		: _lowerDiagonal(std::move(rhs._lowerDiagonal)), _diagonal(std::move(rhs._diagonal)), _upperDiagonal(std::move(rhs._upperDiagonal))
	{
	}

	template<typename T, Provider ProviderT>
	TridiagonalMatrix<T, ProviderT>& TridiagonalMatrix<T, ProviderT>::operator=(const TridiagonalMatrix& rhs) noexcept
	{
		_lowerDiagonal = rhs._lowerDiagonal;
		_diagonal = rhs._diagonal;
		_upperDiagonal = rhs._upperDiagonal;

		return *this;
	}

	template<typename T, Provider ProviderT>
	TridiagonalMatrix<T, ProviderT>& TridiagonalMatrix<T, ProviderT>::operator=(TridiagonalMatrix&& rhs) noexcept
	{
		_lowerDiagonal = std::move(rhs._lowerDiagonal);
		_diagonal = std::move(rhs._diagonal);
		_upperDiagonal = std::move(rhs._upperDiagonal);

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
	std::vector<T> TridiagonalMatrix<T, ProviderT>::Get() const noexcept
	{
		LA_ASSUME(Rows() >= 3);

		std::vector<T> ret(Rows() * Cols());

		auto lowerDiag = _lowerDiagonal.Get();
		auto diag = _diagonal.Get();
		auto upperDiag = _upperDiagonal.Get();

		LA_ASSUME(diag.size() >= 3);
		LA_ASSUME(lowerDiag.size() >= 3);
		LA_ASSUME(upperDiag.size() >= 3);
		LA_ASSUME(ret.data() != nullptr);
		LA_ASSUME(diag.data() != nullptr);
		LA_ASSUME(lowerDiag.data() != nullptr);
		LA_ASSUME(upperDiag.data() != nullptr);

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
	Vector<T, ProviderT> TridiagonalMatrix<T, ProviderT>::Dot(const VectorView<const T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha,
																const T beta) const noexcept
	{
		Vector<T, ProviderT> ret(Rows());
		Dot(ret, rhs, lhsOperation, alpha, beta);
		return ret;
	}
	template<typename T, Provider ProviderT>
	void TridiagonalMatrix<T, ProviderT>::Dot(Vector<T, ProviderT>& out, const VectorView<const T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha,
											  const T beta) const noexcept
	{
		la::routines::TridiagonalDot<ProviderT>(out.Data(), _lowerDiagonal.Data(), _diagonal.Data(), _upperDiagonal.Data(), rhs.Data(), _diagonal.Size(), lhsOperation, alpha,
												beta);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> TridiagonalMatrix<T, ProviderT>::Multiply(const MatrixView<const T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha,
																	   const T beta) const noexcept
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
	void TridiagonalMatrix<T, ProviderT>::Multiply(Matrix<T, ProviderT>& out, const MatrixView<const T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha,
												   const T beta) const noexcept
	{
		la::routines::TridiagonalMultiply<ProviderT>(out.Data(), out.LeadingDimension(), _lowerDiagonal.Data(), _diagonal.Data(), _upperDiagonal.Data(), rhs.Data(),
													 rhs.LeadingDimension(), _diagonal.Size(), rhs.Cols(), lhsOperation, alpha, beta);
	}

	template<typename T, Provider ProviderT>
	TridiagonalMatrix<T, ProviderT> TridiagonalMatrix<T, ProviderT>::Transpose() const noexcept
	{
		const auto n = Rows();
		TridiagonalMatrix ret { Vector<T, ProviderT>(n), Vector<T, ProviderT>(n), Vector<T, ProviderT>(n) };
		Transpose(ret);
		return ret;
	}

	template<typename T, Provider ProviderT>
	void TridiagonalMatrix<T, ProviderT>::Transpose(TridiagonalMatrix& ret) const noexcept
	{
		const auto n = Rows();
		LA_ASSUME(ret.Rows() == n);
		LA_ASSUME(&ret != this);
		if (n == 0)
			return;

		ret._diagonal.CopyFrom(_diagonal);
		ret._lowerDiagonal.SubVector(0, 1).Fill(T(0));
		ret._upperDiagonal.SubVector(n - 1, 1).Fill(T(0));
		if (n > 1)
		{
			ret._lowerDiagonal.SubVector(1, n - 1).CopyFrom(_upperDiagonal.SubVector(0, n - 1));
			ret._upperDiagonal.SubVector(0, n - 1).CopyFrom(_lowerDiagonal.SubVector(1, n - 1));
		}
	}

	template<typename T, Provider ProviderT>
	void TridiagonalMatrix<T, ProviderT>::ToBinaryFile(const std::filesystem::path& file) const noexcept
	{
		const auto lower = Rows() > 0 ? _lowerDiagonal.Get() : std::vector<T> {};
		const auto diag = Rows() > 0 ? _diagonal.Get() : std::vector<T> {};
		const auto upper = Rows() > 0 ? _upperDiagonal.Get() : std::vector<T> {};
		npypp::SaveCompressed(file.string(), "lower", lower, { lower.size() }, "w");
		npypp::SaveCompressed(file.string(), "diagonal", diag, { diag.size() }, "a");
		npypp::SaveCompressed(file.string(), "upper", upper, { upper.size() }, "a");
	}

	template<typename T, Provider ProviderT>
	void TridiagonalMatrix<T, ProviderT>::FromBinaryFile(const std::filesystem::path& file) noexcept
	{
		const auto lower = npypp::LoadCompressedFull<T>(file.string(), "lower").data;
		const auto diag = npypp::LoadCompressedFull<T>(file.string(), "diagonal").data;
		const auto upper = npypp::LoadCompressedFull<T>(file.string(), "upper").data;
		LA_ASSUME(lower.size() == diag.size());
		LA_ASSUME(upper.size() == diag.size());

		_lowerDiagonal = Vector<T, ProviderT>(lower);
		_diagonal = Vector<T, ProviderT>(diag);
		_upperDiagonal = Vector<T, ProviderT>(upper);
	}

	// static API
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator*(const TridiagonalMatrix<T, ProviderT>& lhs, const std::type_identity_t<VectorView<const T, ProviderT>>& rhs) noexcept
	{
		return lhs.Dot(rhs);
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> operator*(const TridiagonalMatrix<T, ProviderT>& lhs, const std::type_identity_t<MatrixView<const T, ProviderT>>& rhs) noexcept
	{
		return lhs.Multiply(rhs);
	}
}	 // namespace la
