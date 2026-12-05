
#include "IgnoreWarning.h"

namespace la
{
	// constructors
	template<typename T, MemoryDomain DomainT>
	TridiagonalMatrix<T, DomainT>::TridiagonalMatrix(const std::vector<Row>& rows) noexcept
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

		_lowerDiagonal = Vector<T, DomainT>(lowerDiagonal);
		_diagonal = Vector<T, DomainT>(diagonal);
		_upperDiagonal = Vector<T, DomainT>(upperDiagonal);
	}

	template<typename T, MemoryDomain DomainT>
	template<typename LowerDiag, typename MainDiag, typename UpperDiag>
	TridiagonalMatrix<T, DomainT>::TridiagonalMatrix(LowerDiag&& lowerDiagonal, MainDiag&& mainDiagonal, UpperDiag&& upperDiagonal) noexcept
		: _lowerDiagonal(std::forward<LowerDiag>(lowerDiagonal)), _diagonal(std::forward<MainDiag>(mainDiagonal)), _upperDiagonal(std::forward<UpperDiag>(upperDiagonal))
	{
		LA_ASSUME(_lowerDiagonal.Size() == _diagonal.Size());
		LA_ASSUME(_upperDiagonal.Size() == _diagonal.Size());
	}

	template<typename T, MemoryDomain DomainT>
	TridiagonalMatrix<T, DomainT>::TridiagonalMatrix(const TridiagonalMatrix& rhs) noexcept
		: _lowerDiagonal(rhs._lowerDiagonal), _diagonal(rhs._diagonal), _upperDiagonal(rhs._upperDiagonal)
	{
	}

	template<typename T, MemoryDomain DomainT>
	TridiagonalMatrix<T, DomainT>::TridiagonalMatrix(TridiagonalMatrix&& rhs) noexcept
		: _lowerDiagonal(std::move(rhs._lowerDiagonal)), _diagonal(std::move(rhs._diagonal)), _upperDiagonal(std::move(rhs._upperDiagonal))
	{
	}

	template<typename T, MemoryDomain DomainT>
	TridiagonalMatrix<T, DomainT>& TridiagonalMatrix<T, DomainT>::operator=(const TridiagonalMatrix& rhs) noexcept
	{
		_lowerDiagonal = rhs._lowerDiagonal;
		_diagonal = rhs._diagonal;
		_upperDiagonal = rhs._upperDiagonal;

		return *this;
	}

	template<typename T, MemoryDomain DomainT>
	TridiagonalMatrix<T, DomainT>& TridiagonalMatrix<T, DomainT>::operator=(TridiagonalMatrix&& rhs) noexcept
	{
		_lowerDiagonal = std::move(rhs._lowerDiagonal);
		_diagonal = std::move(rhs._diagonal);
		_upperDiagonal = std::move(rhs._upperDiagonal);

		return *this;
	}

	template<typename T, MemoryDomain DomainT>
	TridiagonalMatrix<T, DomainT>& TridiagonalMatrix<T, DomainT>::MakeIdentity() noexcept
	{
		static constexpr Row row { T(0), T(1), T(0) };
		*this = TridiagonalMatrix<T, DomainT>(std::vector<Row>(Rows(), row));

		return *this;
	}

	template<typename T, MemoryDomain DomainT>
	std::vector<T> TridiagonalMatrix<T, DomainT>::Get() const noexcept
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

	template<typename T, MemoryDomain DomainT>
	Matrix<T, DomainT> TridiagonalMatrix<T, DomainT>::AsDense() const noexcept
	{
		return Matrix<T, DomainT>{ Get(), Rows(), Cols() };
	}

	template<typename T, MemoryDomain DomainT>
	SparseMatrix<T, DomainT> TridiagonalMatrix<T, DomainT>::AsSparse() const noexcept
	{
		using Triple = typename SparseMatrix<T, DomainT>::SparseKeyValueTriple;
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
		return SparseMatrix<T, DomainT>{ triples, Rows(), Cols() };
	}

	template<typename T, MemoryDomain DomainT>
	const Vector<T, DomainT>& TridiagonalMatrix<T, DomainT>::GetLowerDiagonal() const noexcept
	{
		return _lowerDiagonal;
	}
	template<typename T, MemoryDomain DomainT>
	const Vector<T, DomainT>& TridiagonalMatrix<T, DomainT>::GetDiagonal() const noexcept
	{
		return _diagonal;
	}
	template<typename T, MemoryDomain DomainT>
	const Vector<T, DomainT>& TridiagonalMatrix<T, DomainT>::GetUpperDiagonal() const noexcept
	{
		return _upperDiagonal;
	}

	template<typename T, MemoryDomain DomainT>
	Vector<T, DomainT> TridiagonalMatrix<T, DomainT>::Dot(const VectorView<const T, DomainT>& rhs, const MatrixOperation lhsOperation, const T alpha,
																const T beta) const noexcept
	{
		Vector<T, DomainT> ret(Rows());
		Dot(ret, rhs, lhsOperation, alpha, beta);
		return ret;
	}
	template<typename T, MemoryDomain DomainT>
	void TridiagonalMatrix<T, DomainT>::Dot(Vector<T, DomainT>& out, const VectorView<const T, DomainT>& rhs, const MatrixOperation lhsOperation, const T alpha,
											  const T beta) const noexcept
	{
		if constexpr (OnHost<DomainT>())
			la::host::kernel::TridiagonalDot(out.Data(), _lowerDiagonal.Data(), _diagonal.Data(), _upperDiagonal.Data(), rhs.Data(), _diagonal.Size(), lhsOperation,
														alpha, beta);
		else
			LA_CUDA_CHECK(la::routines::cuda::TridiagonalDot(out.Data(), _lowerDiagonal.Data(), _diagonal.Data(), _upperDiagonal.Data(), rhs.Data(), _diagonal.Size(),
														  lhsOperation, alpha, beta));
	}

	template<typename T, MemoryDomain DomainT>
	Matrix<T, DomainT> TridiagonalMatrix<T, DomainT>::Multiply(const MatrixView<const T, DomainT>& rhs, const MatrixOperation lhsOperation, const T alpha,
																	   const T beta) const noexcept
	{
		std::size_t nRows = 0;
		if (lhsOperation == MatrixOperation::None)
			nRows = Rows();
		else
			nRows = Cols();

		Matrix<T, DomainT> ret(nRows, rhs.Cols());
		Multiply(ret, rhs, lhsOperation, alpha, beta);

		return ret;
	}
	template<typename T, MemoryDomain DomainT>
	void TridiagonalMatrix<T, DomainT>::Multiply(Matrix<T, DomainT>& out, const MatrixView<const T, DomainT>& rhs, const MatrixOperation lhsOperation, const T alpha,
												   const T beta) const noexcept
	{
		if constexpr (OnHost<DomainT>())
			la::host::kernel::TridiagonalMultiply(out.Data(), out.LeadingDimension(), _lowerDiagonal.Data(), _diagonal.Data(), _upperDiagonal.Data(), rhs.Data(),
															 rhs.LeadingDimension(), _diagonal.Size(), rhs.Cols(), lhsOperation, alpha, beta);
		else
			LA_CUDA_CHECK(la::routines::cuda::TridiagonalMultiply(out.Data(), out.LeadingDimension(), _lowerDiagonal.Data(), _diagonal.Data(), _upperDiagonal.Data(), rhs.Data(),
															   rhs.LeadingDimension(), _diagonal.Size(), rhs.Cols(), lhsOperation, alpha, beta));
	}

	template<typename T, MemoryDomain DomainT>
	TridiagonalMatrix<T, DomainT> TridiagonalMatrix<T, DomainT>::Transpose() const noexcept
	{
		const auto n = Rows();
		TridiagonalMatrix ret { Vector<T, DomainT>(n), Vector<T, DomainT>(n), Vector<T, DomainT>(n) };
		Transpose(ret);
		return ret;
	}

	template<typename T, MemoryDomain DomainT>
	void TridiagonalMatrix<T, DomainT>::Transpose(TridiagonalMatrix& ret) const noexcept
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

	template<typename T, MemoryDomain DomainT>
	void TridiagonalMatrix<T, DomainT>::ToBinaryFile(const std::filesystem::path& file) const noexcept
	{
		const auto lower = Rows() > 0 ? _lowerDiagonal.Get() : std::vector<T> {};
		const auto diag = Rows() > 0 ? _diagonal.Get() : std::vector<T> {};
		const auto upper = Rows() > 0 ? _upperDiagonal.Get() : std::vector<T> {};
		npypp::SaveCompressed(file.string(), "lower", lower, { lower.size() }, "w");
		npypp::SaveCompressed(file.string(), "diagonal", diag, { diag.size() }, "a");
		npypp::SaveCompressed(file.string(), "upper", upper, { upper.size() }, "a");
	}

	template<typename T, MemoryDomain DomainT>
	void TridiagonalMatrix<T, DomainT>::FromBinaryFile(const std::filesystem::path& file) noexcept
	{
		const auto lower = npypp::LoadCompressedFull<T>(file.string(), "lower").data;
		const auto diag = npypp::LoadCompressedFull<T>(file.string(), "diagonal").data;
		const auto upper = npypp::LoadCompressedFull<T>(file.string(), "upper").data;
		LA_ASSUME(lower.size() == diag.size());
		LA_ASSUME(upper.size() == diag.size());

		_lowerDiagonal = Vector<T, DomainT>(lower);
		_diagonal = Vector<T, DomainT>(diag);
		_upperDiagonal = Vector<T, DomainT>(upper);
	}

	// static API
	template<typename T, MemoryDomain DomainT>
	Vector<T, DomainT> operator*(const TridiagonalMatrix<T, DomainT>& lhs, const std::type_identity_t<VectorView<const T, DomainT>>& rhs) noexcept
	{
		return lhs.Dot(rhs);
	}
	template<typename T, MemoryDomain DomainT>
	Matrix<T, DomainT> operator*(const TridiagonalMatrix<T, DomainT>& lhs, const std::type_identity_t<MatrixView<const T, DomainT>>& rhs) noexcept
	{
		return lhs.Multiply(rhs);
	}
}	 // namespace la
