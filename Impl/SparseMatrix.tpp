
#include "IgnoreWarning.h"

namespace la
{
	// constructors
	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>::SparseMatrix(std::vector<SparseKeyValueTriple>& keyValueTriples, const std::size_t nRows, const std::size_t nCols) noexcept : Base(true)
	{
		assert(std::is_sorted(keyValueTriples.begin(), keyValueTriples.end()));

		_buffer.nRows = nRows;
		_buffer.nCols = nCols;
		_buffer.size = keyValueTriples.size();

		std::vector<T> values(keyValueTriples.size());
		std::vector<int> nonZeroColumnIndices(keyValueTriples.size());
		std::vector<int> nNonZeroRows(nRows + 1, 0);

		std::size_t previousRow;
		std::size_t lastRow = 0;
		for (std::size_t i = 0; i < keyValueTriples.size(); ++i)
		{
			values[i] = keyValueTriples[i].value;
			nonZeroColumnIndices[i] = static_cast<int>(keyValueTriples[i].colIndex);
			if (i > 0 && lastRow != keyValueTriples[i].rowIndex)
			{
				previousRow = lastRow;
				lastRow = keyValueTriples[i].rowIndex;

				assert(previousRow < lastRow);
				const auto nnz = nNonZeroRows[1 + previousRow];
				for (std::size_t j = previousRow + 1; j < lastRow; ++j)
					nNonZeroRows[1 + j] = nnz;
				nNonZeroRows[1 + lastRow] += nNonZeroRows[1 + previousRow];
			}
			++nNonZeroRows[1 + lastRow];
		}
		// populate remaining part
		std::fill(nNonZeroRows.begin() + 2 + static_cast<long>(lastRow), nNonZeroRows.end(), nNonZeroRows[1 + lastRow]);
		assert(static_cast<std::size_t>(nNonZeroRows.back()) == NonZeroes());

		// nonZeroColumnIndices allocation
		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nzColIdxBuffer { 0x0, _buffer.size };
		this->Alloc(nzColIdxBuffer);
		_buffer.nonZeroColumnIndices = nzColIdxBuffer.pointer;
		Vector<int, ProviderT> tmpNzColIdx(nzColIdxBuffer);
		tmpNzColIdx.CopyFrom(nonZeroColumnIndices);

		// nNonZeroRows allocation
		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nnzRowsBuffer { 0x0, nRows + 1 };
		this->Alloc(nnzRowsBuffer);
		_buffer.nNonZeroRows = nnzRowsBuffer.pointer;
		Vector<int, ProviderT> tmpNnzRows(nnzRowsBuffer);
		tmpNnzRows.CopyFrom(nNonZeroRows);

		// values allocation
		this->Alloc(_buffer);
		Vector<T, ProviderT> tmpValues(_buffer);
		tmpValues.CopyFrom(values);

		this->AllocateCsrHandle(_buffer);
	}

	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>::SparseMatrix(const SparseMatrix& rhs) noexcept : Base(true)
	{
		_buffer.nRows = rhs._buffer.nRows;
		_buffer.nCols = rhs._buffer.nCols;
		_buffer.size = rhs._buffer.size;

		// nonZeroColumnIndices copy
		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nzColIdxBuffer { 0x0, _buffer.size };
		this->Alloc(nzColIdxBuffer);
		_buffer.nonZeroColumnIndices = nzColIdxBuffer.pointer;
		Vector<int, ProviderT> tmpNzColIdx(nzColIdxBuffer);
		tmpNzColIdx.CopyFrom(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.nonZeroColumnIndices, rhs._buffer.size });

		// nNonZeroRows copy
		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nnzRowsBuffer { 0x0, _buffer.nRows + 1 };
		this->Alloc(nnzRowsBuffer);
		_buffer.nNonZeroRows = nnzRowsBuffer.pointer;
		Vector<int, ProviderT> tmpNnzRows(nnzRowsBuffer);
		tmpNnzRows.CopyFrom(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.nNonZeroRows, rhs._buffer.nRows + 1 });

		// values copy
		this->Alloc(_buffer);
		Vector<T, ProviderT> tmpValues(_buffer);
		tmpValues.CopyFrom(rhs._buffer);

		this->AllocateCsrHandle(_buffer);
	}
	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>::SparseMatrix(SparseMatrix&& rhs) noexcept : Base(std::move(rhs)), _buffer(rhs._buffer)
	{
		rhs._buffer = {};
	}
	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>& SparseMatrix<T, ProviderT>::operator=(const SparseMatrix& rhs) noexcept
	{
		// deallocate only if it's been previously allocated with different size
		bool needAlloc = _buffer.pointer == 0x0;
		if (!needAlloc && (_buffer.size != rhs.Size() || _buffer.nRows != rhs._buffer.nRows))
		{
			needAlloc = true;
			this->~SparseMatrix();
		}

		if (needAlloc)
		{
			_buffer.size = rhs._buffer.size;
			_buffer.nRows = rhs._buffer.nRows;
			_buffer.nCols = rhs._buffer.nCols;

			this->Alloc(_buffer);
			{
				buffer::MemoryBuffer<ProviderT, MathDomain::Int> buf { _buffer.nonZeroColumnIndices, _buffer.size };
				this->Alloc(buf);
				_buffer.nonZeroColumnIndices = buf.pointer;
			}
			{
				buffer::MemoryBuffer<ProviderT, MathDomain::Int> buf { _buffer.nNonZeroRows, _buffer.nRows + 1 };
				this->Alloc(buf);
				_buffer.nNonZeroRows = buf.pointer;
			}
			this->AllocateCsrHandle(_buffer);
		}

		// copy values
		{
			buffer::MemoryBuffer<ProviderT, Domain> buf { _buffer.pointer, _buffer.size };
			Base::CopyFrom(buf, buffer::MemoryBuffer<ProviderT, Domain> { rhs._buffer.pointer, rhs._buffer.size });
		}

		// nonZeroColumnIndices copy
		{
			buffer::MemoryBuffer<ProviderT, MathDomain::Int> buf { _buffer.nonZeroColumnIndices, _buffer.size };
			Base::CopyFrom(buf, buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.nonZeroColumnIndices, rhs._buffer.size });
		}

		// nNonZeroRows copy
		{
			buffer::MemoryBuffer<ProviderT, MathDomain::Int> buf { _buffer.nNonZeroRows, _buffer.nRows + 1 };
			Base::CopyFrom(buf, buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.nNonZeroRows, rhs._buffer.nRows + 1 });
		}

		return *this;
	}
	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>& SparseMatrix<T, ProviderT>::operator=(SparseMatrix&& rhs) noexcept
	{
		// need to deallocate as we're taking over the rhs memory
		if (_buffer.pointer != 0x0)
			this->~SparseMatrix();

		Base::operator=(std::move(rhs));
		_buffer = rhs._buffer;
		rhs._buffer = {};
		return *this;
	}

	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>::SparseMatrix(const la::buffer::SparseMemoryTile<ProviderT, Domain>& nonOwningBuffer) noexcept : Base(false), _buffer(nonOwningBuffer)
	{
		this->AllocateCsrHandle(_buffer);
	}

	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>::~SparseMatrix() noexcept
	{
		this->Free(_buffer);

		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nzColIdx { _buffer.nonZeroColumnIndices, _buffer.size };
		this->Free(nzColIdx);

		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nnzRows { _buffer.nNonZeroRows, _buffer.nRows + 1 };
		this->Free(nnzRows);

		if (_buffer.thirdPartyHandle != 0x0)
			this->FreeCsrHandle(_buffer);
	}

	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>& SparseMatrix<T, ProviderT>::MakeIdentity() noexcept
	{
		assert(Rows() == Cols());

		std::vector<SparseKeyValueTriple> triples(Rows());
		for (std::size_t i = 0; i < triples.size(); ++i)
		{
			triples[i].rowIndex = i;
			triples[i].colIndex = i;
			triples[i].value = T(1);
		}
		*this = SparseMatrix<T, ProviderT>(triples, Rows(), Cols());
		return *this;
	}

	template<typename T, Provider ProviderT>
	std::vector<T> SparseMatrix<T, ProviderT>::Get() const noexcept
	{
		const auto values = Vector<T, ProviderT>(_buffer).Get();
		const auto nonZeroColumnIndices = Vector<int, ProviderT>(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.nonZeroColumnIndices, NonZeroes() }).Get();
		auto nNonZeroRows = Vector<int, ProviderT>(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.nNonZeroRows, Rows() + 1 }).Get();
		nNonZeroRows.emplace_back(_buffer.size);

		std::vector<T> ret(Size());
		std::size_t nz = 0;
		for (std::size_t i = 0; i < Rows(); i++)
		{
			const auto nNonZeroInRow = static_cast<std::size_t>(nNonZeroRows[i + 1] - nNonZeroRows[i]);
			for (std::size_t j = 0; j < nNonZeroInRow; j++)
			{
				ret[i + static_cast<std::size_t>(nonZeroColumnIndices[nz]) * Rows()] = values[nz];
				nz++;
			}
		}
		assert(nz == NonZeroes());

		return ret;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> SparseMatrix<T, ProviderT>::AsDense() const noexcept
	{
		return Matrix<T, ProviderT> { Get(), Rows(), Cols() };
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> SparseMatrix<T, ProviderT>::Dot(const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha, const T beta) const noexcept
	{
		Vector<T, ProviderT> ret(Rows());
		Vector<T, ProviderT> workBuffer;
		Dot(ret, rhs, workBuffer, lhsOperation, alpha, beta);

		return ret;
	}
	template<typename T, Provider ProviderT>
	void SparseMatrix<T, ProviderT>::Dot(Vector<T, ProviderT>& out, const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha, const T beta) const noexcept
	{
		Vector<T, ProviderT> workBuffer;
		Dot(out, rhs, workBuffer, lhsOperation, alpha, beta);
	}

	template<typename T, Provider ProviderT>
	void SparseMatrix<T, ProviderT>::Dot(Vector<T, ProviderT>& out, const Vector<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const MatrixOperation lhsOperation, const T alpha,
										 const T beta) const noexcept
	{
		if (lhsOperation == MatrixOperation::None)
		{
			assert(Cols() == rhs.Size());
			assert(Rows() == out.Size());
		}
		else
		{
			assert(Rows() == rhs.Size());
			assert(Cols() == out.Size());
		}

		Base::Dot(out.GetBuffer(), _buffer, rhs.GetBuffer(), workBuffer.GetBuffer(), lhsOperation, alpha, beta);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> SparseMatrix<T, ProviderT>::Multiply(const Matrix<T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha, const T beta) const noexcept
	{
		std::size_t nRows;
		if (lhsOperation == MatrixOperation::None)
			nRows = Rows();
		else
			nRows = Cols();

		Matrix<T, ProviderT> ret(nRows, rhs.Cols());
		Multiply(ret, rhs, lhsOperation, alpha, beta);

		return ret;
	}
	template<typename T, Provider ProviderT>
	void SparseMatrix<T, ProviderT>::Multiply(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha, const T beta) const noexcept
	{
		Vector<T, ProviderT> workBuffer;
		Multiply(out, rhs, workBuffer, false, lhsOperation, alpha, beta);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> SparseMatrix<T, ProviderT>::Multiply(const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const MatrixOperation lhsOperation, const T alpha,
															  const T beta) const noexcept
	{
		return Multiply(rhs, workBuffer, false, lhsOperation, alpha, beta);
	}
	template<typename T, Provider ProviderT>
	void SparseMatrix<T, ProviderT>::Multiply(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const MatrixOperation lhsOperation, const T alpha,
											  const T beta) const noexcept
	{
		Multiply(out, rhs, workBuffer, false, lhsOperation, alpha, beta);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> SparseMatrix<T, ProviderT>::Multiply(const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess, const MatrixOperation lhsOperation,
															  const T alpha, const T beta) const noexcept
	{
		std::size_t nRows;
		if (lhsOperation == MatrixOperation::None)
			nRows = Rows();
		else
			nRows = Cols();

		Matrix<T, ProviderT> ret(nRows, rhs.Cols());
		Multiply(ret, rhs, workBuffer, preprocess, lhsOperation, alpha, beta);

		return ret;
	}
	template<typename T, Provider ProviderT>
	void SparseMatrix<T, ProviderT>::Multiply(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess, const MatrixOperation lhsOperation,
											  const T alpha, const T beta) const noexcept
	{
		Base::Multiply(out.GetBuffer(), _buffer, rhs.GetBuffer(), workBuffer.GetBuffer(), preprocess, lhsOperation, alpha, beta);
	}

	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT> SparseMatrix<T, ProviderT>::Add(const SparseMatrix& rhs, const T alpha) noexcept
	{
		SparseMatrix ret(*this);
		ret.AddEqual(rhs, alpha);

		return ret;
	}
	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>& SparseMatrix<T, ProviderT>::AddEqual(const SparseMatrix& rhs, const T alpha) noexcept
	{
		Base::AddEqual(_buffer, rhs._buffer, alpha);
		return *this;
	}
	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>& SparseMatrix<T, ProviderT>::Scale(const T alpha) noexcept
	{
		Base::Scale(_buffer, alpha);
		return *this;
	}

	// static API
	template<typename OStream, typename T, Provider ProviderT>
	[[nodiscard]] OStream& operator<<(OStream& os, const SparseMatrix<T, ProviderT>& m)
	{
		const auto mat = m.Get();

		for (std::size_t i = 0; i < m.Rows(); ++i)
		{
			for (std::size_t j = 0; j < m.Cols(); ++j)
				os << mat[i + j * m.Rows()] << ",";
			os << "\n";
		}

		return os;
	}

	template<typename T, Provider ProviderT>
	constexpr SparseMatrix<T, ProviderT> SparseEye(const std::size_t nRows) noexcept
	{
		std::vector<typename SparseMatrix<T, ProviderT>::SparseKeyValueTriple> triples;
		triples.reserve(nRows);
		for (std::size_t i = 0; i < nRows; ++i)
			triples.emplace_back(i, i, T(1));

		return SparseMatrix<T, ProviderT>(triples, nRows, nRows);
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator*(const SparseMatrix<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept
	{
		return lhs.Dot(rhs);
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> operator*(const SparseMatrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept
	{
		return lhs.Multiply(rhs);
	}
	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT> operator+(const SparseMatrix<T, ProviderT>& lhs, const SparseMatrix<T, ProviderT>& rhs) noexcept
	{
		return lhs.Add(rhs);
	}
}	 // namespace la
