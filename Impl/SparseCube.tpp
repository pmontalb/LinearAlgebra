
namespace la
{
	// constructors
	template<typename T, Provider ProviderT>
	SparseCube<T, ProviderT>::SparseCube(std::vector<std::vector<SparseKeyValueTriple>>& keyValueTriples, const std::size_t nRows, const std::size_t nCols) noexcept : Base(true)
	{
		assert(nRows > 0);
		assert(nCols > 0);
		assert(!keyValueTriples.empty());

		_buffer.nRows = nRows;
		_buffer.nCols = nCols;
		_buffer.nCubes = keyValueTriples.size();

		const auto nNonZeros = std::accumulate(keyValueTriples.begin(), keyValueTriples.end(), 0ul, [](const auto x, const auto& kvt) { return x + kvt.size(); });
		_buffer.size = nNonZeros;

		std::vector<T> values;
		values.reserve(nNonZeros);

		std::vector<int> nonZeroColumnIndices;
		nonZeroColumnIndices.reserve(nNonZeros);

		std::vector<int> nNonZeroRows((nRows + 1) * keyValueTriples.size(), 0);

		for (std::size_t k = 0; k < keyValueTriples.size(); ++k)
		{
			nNonZeroRows[0 + k * (nRows + 1)] = 0;

			std::size_t previousRow;
			std::size_t lastRow = 0;
			for (std::size_t i = 0; i < keyValueTriples[k].size(); ++i)
			{
				values.push_back(keyValueTriples[k][i].value);
				nonZeroColumnIndices.push_back(static_cast<int>(keyValueTriples[k][i].colIndex));
				if (i > 0 && lastRow != keyValueTriples[k][i].rowIndex)
				{
					previousRow = lastRow;
					lastRow = keyValueTriples[k][i].rowIndex;

					assert(previousRow < lastRow);
					const auto nnz = nNonZeroRows[1 + previousRow + k * (nRows + 1)];
					for (std::size_t j = previousRow + 1; j < lastRow; ++j)
						nNonZeroRows[1 + j] = nnz;
					nNonZeroRows[1 + lastRow + k * (nRows + 1)] += nNonZeroRows[1 + previousRow + k * (nRows + 1)];
				}
				++nNonZeroRows[1 + lastRow + k * (nRows + 1)];
			}
			// populate remaining part
			for (std::size_t j = 2 + lastRow + k * (nRows + 1); j < (k + 1) * (nRows + 1); ++j)
				nNonZeroRows[j] = nNonZeroRows[1 + lastRow + k * (nRows + 1)];
			assert(static_cast<std::size_t>(nNonZeroRows[(k + 1) * (nRows + 1) - 1]) == keyValueTriples[k].size());

			// only the same sparsity pattern is supported
			assert(keyValueTriples[k].size() == keyValueTriples[0].size());
		}
		assert(values.size() == nNonZeros);
		assert(nonZeroColumnIndices.size() == nNonZeros);

		// nonZeroColumnIndices allocation
		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nzColIdxBuffer { 0x0, _buffer.size };
		this->Alloc(nzColIdxBuffer);
		_buffer.nonZeroColumnIndices = nzColIdxBuffer.pointer;
		Vector<int, ProviderT> tmpNzColIdx(nzColIdxBuffer);
		tmpNzColIdx.CopyFrom(nonZeroColumnIndices);

		// nNonZeroRows allocation
		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nnzRowsBuffer { 0x0, (nRows + 1) * Matrices() };
		this->Alloc(nnzRowsBuffer);
		_buffer.nNonZeroRows = nnzRowsBuffer.pointer;
		Vector<int, ProviderT> tmpNnzRows(nnzRowsBuffer);
		tmpNnzRows.CopyFrom(nNonZeroRows);

		// values allocation
		this->Alloc(_buffer);
		Vector<T, ProviderT> tmpValues(_buffer);
		tmpValues.CopyFrom(values);

		auto tmp = buffer::ExtractSparseMatrixBufferFromCube(_buffer, 0);
		this->AllocateCsrHandle(tmp);
		_buffer.thirdPartyHandle = tmp.thirdPartyHandle;

		SetUp(Matrices());
	}

	template<typename T, Provider ProviderT>
	SparseCube<T, ProviderT>::SparseCube(const SparseCube& rhs) noexcept : Base(true)
	{
		_buffer.nRows = rhs.Rows();
		_buffer.nCols = rhs.Cols();
		_buffer.nCubes = rhs.Matrices();
		_buffer.size = rhs.NonZeroes();

		// nonZeroColumnIndices copy
		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nzColIdxBuffer { 0x0, _buffer.size };
		this->Alloc(nzColIdxBuffer);
		_buffer.nonZeroColumnIndices = nzColIdxBuffer.pointer;
		Vector<int, ProviderT> tmpNzColIdx(nzColIdxBuffer);
		tmpNzColIdx.CopyFrom(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.nonZeroColumnIndices, rhs._buffer.size });

		// nNonZeroRows copy
		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nnzRowsBuffer { 0x0, (_buffer.nRows + 1) * rhs.Matrices() };
		this->Alloc(nnzRowsBuffer);
		_buffer.nNonZeroRows = nnzRowsBuffer.pointer;
		Vector<int, ProviderT> tmpNnzRows(nnzRowsBuffer);
		tmpNnzRows.CopyFrom(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.nNonZeroRows, rhs._buffer.nRows + 1 });

		// values copy
		this->Alloc(_buffer);
		Vector<T, ProviderT> tmpValues(_buffer);
		tmpValues.CopyFrom(rhs._buffer);

		auto tmp = buffer::ExtractSparseMatrixBufferFromCube(_buffer, 0);
		tmp.size /= Matrices();
		this->AllocateCsrHandle(tmp);
		_buffer.thirdPartyHandle = tmp.thirdPartyHandle;

		SetUp(Matrices());
	}

	template<typename T, Provider ProviderT>
	SparseCube<T, ProviderT>::SparseCube(SparseCube&& rhs) noexcept : Base(std::move(rhs)), _buffer(rhs._buffer)
	{
		rhs._buffer = {};
		SetUp(Matrices());
	}

	template<typename T, Provider ProviderT>
	SparseCube<T, ProviderT>& SparseCube<T, ProviderT>::operator=(SparseCube&& rhs) noexcept
	{
		// need to deallocate as we're taking over the rhs memory
		if (_buffer.pointer != 0x0)
			this->~SparseCube();

		Base::operator=(std::move(rhs));
		_buffer = rhs._buffer;
		rhs._buffer = {};

		SetUp(Matrices());
		return *this;
	}

	template<typename T, Provider ProviderT>
	SparseCube<T, ProviderT>& SparseCube<T, ProviderT>::operator=(const SparseCube& rhs) noexcept
	{
		// deallocate only if it's been previously allocated with different size
		bool needAlloc = _buffer.pointer == 0x0;
		if (!needAlloc && _buffer.size != rhs.Size())
		{
			needAlloc = true;
			this->~SparseCube();
		}

		_buffer.size = rhs.Size();
		_buffer.nRows = rhs.Rows();
		_buffer.nCols = rhs.Cols();
		_buffer.nCubes = rhs.Matrices();

		if (needAlloc)
		{
			this->Alloc(_buffer);
			this->Alloc(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.nonZeroColumnIndices, _buffer.size });
			this->Alloc(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.nNonZeroRows, (_buffer.nRows + 1) * Matrices() });

			auto tmp = buffer::ExtractSparseMatrixBufferFromCube(_buffer, 0);
			tmp.size /= Matrices();
			this->AllocateCsrHandle(tmp);
			_buffer.thirdPartyHandle = tmp.thirdPartyHandle;
		}

		// copy values
		Base::CopyFrom(buffer::MemoryBuffer<ProviderT, Domain> { _buffer.pointer, _buffer.size }, buffer::MemoryBuffer<ProviderT, Domain> { rhs._buffer.pointer, rhs._buffer.size });

		// nonZeroColumnIndices copy
		Base::CopyFrom(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.nonZeroColumnIndices, _buffer.size },
					   buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.nonZeroColumnIndices, rhs._buffer.size });

		// nNonZeroRows copy
		Base::CopyFrom(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.nNonZeroRows, (_buffer.nRows + 1) * Matrices() },
					   buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.nNonZeroRows, (rhs.nRows + 1) * rhs.Matrices() });

		SetUp(Matrices());

		return *this;
	}

	template<typename T, Provider ProviderT>
	void SparseCube<T, ProviderT>::SetUp(const std::size_t nMatrices) noexcept
	{
		_matrices.clear();
		_matrices.reserve(nMatrices);

		// sparsity pattern is homogenous
		assert(NonZeroes() % Matrices() == 0);
		const auto nonZerosPerMatrix = NonZeroes() / Matrices();
		for (std::size_t i = 0; i < nMatrices; i++)
			_matrices.emplace_back(la::buffer::SparseMemoryTile<ProviderT, Domain> { _buffer.pointer + i * nonZerosPerMatrix * _buffer.ElementarySize(), nonZerosPerMatrix,
																					 _buffer.nonZeroColumnIndices + i * nonZerosPerMatrix * sizeof(int),
																					 _buffer.nNonZeroRows + i * (Rows() + 1) * sizeof(int), _buffer.nRows, _buffer.nCols, _buffer.leadingDimension });

		assert(_matrices.size() == nMatrices);
	}

	template<typename T, Provider ProviderT>
	SparseCube<T, ProviderT>::~SparseCube() noexcept
	{
		this->Free(_buffer);

		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nzColIdx { _buffer.nonZeroColumnIndices, _buffer.size };
		this->Free(nzColIdx);

		buffer::MemoryBuffer<ProviderT, MathDomain::Int> nnzRows { _buffer.nNonZeroRows, (_buffer.nRows + 1) * Matrices() };
		this->Free(nnzRows);

		if (_buffer.thirdPartyHandle != 0x0)
			this->FreeCsrHandle(_buffer);
	}

	template<typename T, Provider ProviderT>
	const SparseMatrix<T, ProviderT>& SparseCube<T, ProviderT>::GetMatrix(const std::size_t matrix) const noexcept
	{
		return _matrices[matrix];
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> SparseCube<T, ProviderT>::BatchedDot(const Matrix<T, ProviderT>& rhs) const noexcept
	{
		Matrix<T, ProviderT> out(Rows(), Matrices());
		BatchedDot(out, rhs);
		return out;
	}
	template<typename T, Provider ProviderT>
	void SparseCube<T, ProviderT>::BatchedDot(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs) const noexcept
	{
		assert(out.Rows() == Rows());
		assert(out.Cols() == rhs.Cols());
		assert(out.Cols() == rhs.Cols());
		assert(Matrices() == rhs.Cols());
		Base::BatchedDot(out.GetBuffer(), _buffer, rhs.GetBuffer(), Rows() + 1, NonZeroes() / Matrices(), rhs.Rows(), MatrixOperation::None, T(1), T(0));
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> SparseCube<T, ProviderT>::BatchedDot(const Vector<T, ProviderT>& rhs) const noexcept
	{
		Matrix<T, ProviderT> out(Rows(), Matrices());
		BatchedDot(out, rhs);
		return out;
	}
	template<typename T, Provider ProviderT>
	void SparseCube<T, ProviderT>::BatchedDot(Matrix<T, ProviderT>& out, const Vector<T, ProviderT>& rhs) const noexcept
	{
		assert(out.Rows() == Rows());
		assert(out.Cols() == Matrices());

		Base::BatchedDot(out.GetBuffer(), _buffer, buffer::MemoryTile<ProviderT, Domain> { rhs.GetBuffer() }, Rows() + 1, NonZeroes() / Matrices(), 0, MatrixOperation::None, T(1), T(0));
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> SparseCube<T, ProviderT>::BatchedMultiply(const Cube<T, ProviderT>& rhs) const noexcept
	{
		Vector<T, ProviderT> workBuffer;
		return BatchedMultiply(rhs, workBuffer);
	}

	template<typename T, Provider ProviderT>
	void SparseCube<T, ProviderT>::BatchedMultiply(Cube<T, ProviderT>& out, const Cube<T, ProviderT>& rhs) const noexcept
	{
		Vector<T, ProviderT> workBuffer;
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> SparseCube<T, ProviderT>::BatchedMultiply(const Matrix<T, ProviderT>& rhs) const noexcept
	{
		Vector<T, ProviderT> workBuffer;
		return BatchedMultiply(rhs, workBuffer, false);
	}

	template<typename T, Provider ProviderT>
	void SparseCube<T, ProviderT>::BatchedMultiply(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs) const noexcept
	{
		Vector<T, ProviderT> workBuffer;
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> SparseCube<T, ProviderT>::BatchedMultiply(const Cube<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer) const noexcept
	{
		return BatchedMultiply(rhs, workBuffer, false);
	}
	template<typename T, Provider ProviderT>
	void SparseCube<T, ProviderT>::BatchedMultiply(Cube<T, ProviderT>& out, const Cube<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer) const noexcept
	{
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> SparseCube<T, ProviderT>::BatchedMultiply(const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer) const noexcept
	{
		return BatchedMultiply(rhs, workBuffer, false);
	}
	template<typename T, Provider ProviderT>
	void SparseCube<T, ProviderT>::BatchedMultiply(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer) const noexcept
	{
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> SparseCube<T, ProviderT>::BatchedMultiply(const Cube<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess) const noexcept
	{
		Cube<T, ProviderT> out(Rows(), rhs.Cols(), Matrices());
		BatchedMultiply(out, rhs, workBuffer, preprocess);
		return out;
	}
	template<typename T, Provider ProviderT>
	void SparseCube<T, ProviderT>::BatchedMultiply(Cube<T, ProviderT>& out, const Cube<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess) const noexcept
	{
		assert(out.Rows() == Rows());
		assert(Cols() == rhs.Rows());
		assert(out.Cols() == rhs.Cols());
		assert(rhs.Matrices() == Matrices());

		Base::BatchedMultiply(out.GetBuffer(), _buffer, rhs.GetBuffer(), workBuffer.GetBuffer(), preprocess, Rows() + 1, NonZeroes() / Matrices(), rhs.Rows() * rhs.Cols(), MatrixOperation::None, T(1),
							  T(0));
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> SparseCube<T, ProviderT>::BatchedMultiply(const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess) const noexcept
	{
		Cube<T, ProviderT> out(Rows(), rhs.Cols(), Matrices());
		BatchedMultiply(out, rhs, workBuffer, preprocess);
		return out;
	}
	template<typename T, Provider ProviderT>
	void SparseCube<T, ProviderT>::BatchedMultiply(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess) const noexcept
	{
		assert(out.Rows() == Rows());
		assert(Cols() == rhs.Rows());
		assert(out.Cols() == rhs.Cols());
		assert(rhs.Matrices() == Matrices());

		Base::BatchedMultiply(out.GetBuffer(), _buffer, buffer::MemoryCube<ProviderT, Domain> { rhs.GetBuffer() }, workBuffer.GetBuffer(), preprocess, Rows() + 1, NonZeroes() / Matrices(), 0,
							  MatrixOperation::None, T(1), T(0));
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> SparseCube<T, ProviderT>::operator*(const Cube<T, ProviderT>& rhs) const noexcept
	{
		return BatchedMultiply(rhs);
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> SparseCube<T, ProviderT>::operator*(const Matrix<T, ProviderT>& rhs) const noexcept
	{
		return BatchedDot(rhs);
	}

	// static API
	template<typename OStream, typename T, Provider ProviderT>
	[[nodiscard]] OStream& operator<<(OStream& os, const SparseCube<T, ProviderT>& c)
	{
		for (std::size_t k = 0; k < c.Matrices(); ++k)
			os << c.GetMatrix(k) << "\n";

		return os;
	}

}	 // namespace la
