
namespace la
{
	// constructors
	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>::SparseMatrix(std::vector<SparseKeyValueTriple>& keyValueTriples, const std::size_t nRows, const std::size_t nCols) noexcept : Base(true)
	{
		_buffer.nRows = nRows;
		_buffer.nCols = nCols;
		_buffer.size = keyValueTriples.size();

		std::vector<T> values(keyValueTriples.size());
		std::vector<int> nonZeroColumnIndices(keyValueTriples.size());
		std::vector<int> nNonZeroRows(nRows + 1, 0);
		nNonZeroRows[0] = 0;

		std::size_t lastRow = 0;
		for (std::size_t i = 0; i < keyValueTriples.size(); ++i)
		{
			values[i] = keyValueTriples[i].value;
			nonZeroColumnIndices[i] = static_cast<int>(keyValueTriples[i].colIndex);
			if (i > 0 && lastRow != keyValueTriples[i].rowIndex)
				nNonZeroRows[1 + lastRow] += nNonZeroRows[lastRow];
			assert(keyValueTriples[i].rowIndex >= lastRow);
			lastRow = keyValueTriples[i].rowIndex;
			++nNonZeroRows[1 + lastRow];
		}
		// populate last entry
		nNonZeroRows[1 + lastRow] += nNonZeroRows[lastRow];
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
			~SparseMatrix();
		}

		if (needAlloc)
		{
			this->Alloc(_buffer);
			this->Alloc(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.nonZeroColumnIndices, _buffer.size });
			this->Alloc(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.nNonZeroRows, _buffer.nRows + 1 });
			this->AllocateCsrHandle(_buffer);
		}

		// copy values
		Base::CopyFrom(buffer::MemoryBuffer<ProviderT, Domain> { _buffer.pointer, _buffer.size }, buffer::MemoryBuffer<ProviderT, Domain> { rhs._buffer.pointer, rhs._buffer.size });

		// nonZeroColumnIndices copy
		Base::CopyFrom(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.nonZeroColumnIndices, _buffer.size }, buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.nonZeroColumnIndices, rhs._buffer.size });

		// nNonZeroRows copy
		Base::CopyFrom(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.nNonZeroRows, _buffer.nRows + 1 }, buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.nNonZeroRows, rhs._buffer.nRows + 1 });
	}
	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>& SparseMatrix<T, ProviderT>::operator=(SparseMatrix&& rhs) noexcept
	{
		// need to deallocate as we're taking over the rhs memory
		if (_buffer.pointer != 0x0)
			SparseMatrix::~SparseMatrix();

		Base::operator=(std::move(rhs));
		_buffer = rhs._buffer;
		rhs._buffer = {};
		return *this;
	}

	template<typename T, Provider ProviderT>
	SparseMatrix<T, ProviderT>::~SparseMatrix() noexcept
	{
		this->Free(_buffer);

		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nzColIdx{ _buffer.nonZeroColumnIndices, _buffer.size };
		this->Free(nzColIdx);

		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nnzRows{ _buffer.nNonZeroRows, _buffer.nRows + 1 };
		this->Free(nnzRows);
		
		if (_buffer.thirdPartyHandle != 0x0)
			this->FreeCsrHandle(_buffer);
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

}	 // namespace la
